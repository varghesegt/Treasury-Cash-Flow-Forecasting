from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from treasury_risk.config import PipelineConfig, ScenarioSpec
from treasury_risk.models.cashflow_sarimax import SarimaxArtifacts, build_calendar_exog
from treasury_risk.models.volatility_garch import GarchArtifacts


@dataclass(frozen=True)
class MonteCarloArtifacts:
    summary_metrics: pd.DataFrame
    path_outcomes: pd.DataFrame
    sample_fan_paths: pd.DataFrame
    correlation_matrix: pd.DataFrame


def ensure_psd_correlation(corr: np.ndarray, min_eig: float = 1e-4) -> np.ndarray:
    """Project a symmetric matrix onto the correlation PSD cone with unit diagonal."""
    sym = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, min_eig)
    psd = (eigvecs * eigvals_clipped) @ eigvecs.T
    d = np.sqrt(np.diag(psd))
    out = psd / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out


def apply_correlation_stress(corr: np.ndarray, corr_stress: float) -> np.ndarray:
    """Blend baseline correlation toward crisis co-movement regime while preserving PSD."""
    if corr_stress <= 0.0:
        return ensure_psd_correlation(corr)
    n = corr.shape[0]
    crisis = np.full((n, n), 0.70, dtype=float)
    np.fill_diagonal(crisis, 1.0)
    # Preserve negative sign orientation when factors historically hedge (e.g. gold/rates).
    signs = np.where(corr < -0.15, -1.0, 1.0)
    np.fill_diagonal(signs, 1.0)
    blended = (1.0 - corr_stress) * corr + corr_stress * (crisis * signs)
    return ensure_psd_correlation(blended)


def _estimate_rate_vasicek_params(rate_series: np.ndarray) -> tuple[float, float, float]:
    """Estimate daily discrete Vasicek AR(1) mean reversion: r_t - r_{t-1} = kappa*(theta - r_{t-1}) + eps."""
    r_prev = rate_series[:-1]
    dr = np.diff(rate_series)
    x = np.column_stack([np.ones_like(r_prev), r_prev])
    beta, _, _, _ = np.linalg.lstsq(x, dr, rcond=None)
    a, b = float(beta[0]), float(beta[1])
    kappa = float(np.clip(-b, 0.002, 0.05))
    theta = float(np.clip(a / kappa, 0.5, 8.0)) if kappa > 1e-5 else float(np.mean(rate_series))
    resid = dr - (a + b * r_prev)
    sigma_daily = float(np.std(resid, ddof=2))
    return kappa, theta, sigma_daily


def _bootstrap_var_cvar_ci(
    losses: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
    n_boot: int = 400,
) -> tuple[float, float, float, float]:
    """Non-parametric bootstrap 95% CI on VaR and CVaR to verify Monte Carlo precision."""
    n = len(losses)
    vars_b = np.empty(n_boot, dtype=float)
    cvars_b = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample = losses[rng.integers(0, n, size=n)]
        v = float(np.quantile(sample, alpha))
        vars_b[b] = v
        tail = sample[sample >= v]
        cvars_b[b] = float(np.mean(tail)) if len(tail) > 0 else v
    return (
        float(np.quantile(vars_b, 0.025)),
        float(np.quantile(vars_b, 0.975)),
        float(np.quantile(cvars_b, 0.025)),
        float(np.quantile(cvars_b, 0.975)),
    )


def _simulate_scenario_horizon(
    scenario: ScenarioSpec,
    horizon: int,
    n_paths: int,
    antithetic: bool,
    base_mu_daily_usd: np.ndarray,
    future_dates: pd.DatetimeIndex,
    spot_init: dict[str, float],
    ccy_exposures_daily: dict[str, float],
    brent_history_tail: np.ndarray,
    dtb3_history_tail: np.ndarray,
    brent_beta_mwf: float,
    facility_usd: float,
    sarimax_resid_std: float,
    garch_artifacts: GarchArtifacts,
    vasicek_params: tuple[float, float, float],
    base_corr: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run P correlated Monte Carlo paths over H business days for one scenario."""
    factors = ["eur_usd", "gbp_usd", "brent_oil", "gold_usd", "us_3m_yield"]
    corr_stressed = apply_correlation_stress(base_corr, scenario.corr_stress)
    chol = np.linalg.cholesky(corr_stressed)

    if antithetic:
        half = n_paths // 2
        z_half = rng.standard_normal((half, horizon, len(factors)))
        z_indep = np.concatenate([z_half, -z_half], axis=0)
        wc_half = rng.standard_normal((half, horizon))
        wc_eps = np.concatenate([wc_half, -wc_half], axis=0)
        if n_paths % 2 == 1:
            extra_z = rng.standard_normal((1, horizon, len(factors)))
            z_indep = np.concatenate([z_indep, extra_z], axis=0)
            wc_eps = np.concatenate([wc_eps, rng.standard_normal((1, horizon))], axis=0)
    else:
        z_indep = rng.standard_normal((n_paths, horizon, len(factors)))
        wc_eps = rng.standard_normal((n_paths, horizon))

    # Correlated standard normal draws: (P, H, 5)
    z_corr = z_indep @ chol.T

    cal_fut = build_calendar_exog(future_dates[:horizon])
    is_mwf = cal_fut["is_mwf"].to_numpy(dtype=float)
    is_month_end = cal_fut["is_month_end"].to_numpy(dtype=float)

    # Simulate GARCH(1,1) Student-t asset paths for EUR/USD, GBP/USD, Brent Oil, and Gold.
    spot_paths: dict[str, np.ndarray] = {}
    for idx, fname in enumerate(["eur_usd", "gbp_usd", "brent_oil", "gold_usd"]):
        fp = garch_artifacts.factor_params[fname]
        u_norm = norm.cdf(z_corr[:, :, idx])
        u_norm = np.clip(u_norm, 1e-7, 1.0 - 1e-7)
        t_innov = student_t.ppf(u_norm, df=fp.nu) * np.sqrt((fp.nu - 2.0) / fp.nu)
        t_innov = np.clip(t_innov, -6.5, 6.5)

        # Apply Day-1 stress shock to initial spot level where specified.
        s0 = spot_init[fname]
        if fname in ("eur_usd", "gbp_usd"):
            s_curr = np.full(n_paths, s0 * (1.0 + scenario.fx_shock_pct), dtype=float)
        elif fname == "brent_oil":
            s_curr = np.full(n_paths, s0 * (1.0 + scenario.oil_shock_pct), dtype=float)
        else:
            s_curr = np.full(n_paths, s0, dtype=float)

        var_curr = np.full(n_paths, (fp.last_sigma_pct * scenario.vol_multiplier) ** 2, dtype=float)
        omega_s = fp.omega * (scenario.vol_multiplier**2)
        paths = np.empty((n_paths, horizon), dtype=float)

        for t_step in range(horizon):
            sig_t = np.sqrt(np.maximum(var_curr, 1e-8))
            sig_dec = sig_t / 100.0
            # Martingale convexity drift (-0.5 * sigma^2) keeps E[S_t] = S_0 in level space.
            log_ret = -0.5 * (sig_dec**2) + sig_dec * t_innov[:, t_step]
            s_curr = s_curr * np.exp(log_ret)
            paths[:, t_step] = s_curr
            ret_pct = sig_t * t_innov[:, t_step]
            var_curr = omega_s + fp.alpha * (ret_pct**2) + fp.beta * var_curr

        spot_paths[fname] = paths

    # Vasicek mean-reverting US 3M short rate (percentage points) with rate stress shift.
    kappa, theta, sigma_r = vasicek_params
    r_shock_pct = scenario.rate_shock_bps / 100.0
    r0 = spot_init["us_3m_yield"]
    r_curr = np.full(n_paths, max(0.05, r0 + r_shock_pct), dtype=float)
    theta_stressed = max(0.05, theta + r_shock_pct)
    rate_paths = np.empty((n_paths, horizon), dtype=float)
    for t_step in range(horizon):
        dr = kappa * (theta_stressed - r_curr) + (sigma_r * scenario.vol_multiplier) * z_corr[:, t_step, 4]
        r_curr = np.maximum(0.05, r_curr + dr)
        rate_paths[:, t_step] = r_curr

    # USD/AED pegged dynamics: tight micro-band around 3.6725 in normal regimes,
    # explicit de-peg widening in GCC_FX_TAIL stress scenario.
    aed0 = spot_init["usd_aed"]
    aed_target = aed0 * (1.0 + scenario.usd_aed_depeg_pct)
    aed_paths = np.empty((n_paths, horizon), dtype=float)
    aed_curr = np.full(n_paths, aed_target, dtype=float)
    aed_vol = 0.0004 * (5.0 if scenario.usd_aed_depeg_pct > 0 else 1.0)
    for t_step in range(horizon):
        aed_curr = aed_curr + 0.25 * (aed_target - aed_curr) + aed_vol * rng.standard_normal(n_paths)
        aed_paths[:, t_step] = np.clip(aed_curr, 3.55, 4.10)

    # Multi-currency FX translation P&L relative to baseline spot rates.
    eur_ccy_day = np.full(horizon, ccy_exposures_daily["EUR"], dtype=float)
    gbp_ccy_day = np.full(horizon, ccy_exposures_daily["GBP"], dtype=float)
    aed_ccy_day = np.full(horizon, ccy_exposures_daily["AED"], dtype=float)

    fx_pnl_daily = (
        eur_ccy_day[None, :] * (spot_paths["eur_usd"] - spot_init["eur_usd"])
        + gbp_ccy_day[None, :] * (spot_paths["gbp_usd"] - spot_init["gbp_usd"])
        + aed_ccy_day[None, :] * ((1.0 / aed_paths) - (1.0 / aed0))
    )

    # Lagged Brent energy/freight cost pass-through (10-business-day lag).
    # Prepend recent historical Brent levels only for base history before t=0,
    # while Day-1 shock applies from t=0 onward.
    brent_full = np.concatenate(
        [np.broadcast_to(brent_history_tail[-10:], (n_paths, 10)), spot_paths["brent_oil"]], axis=1
    )
    brent_lag10_mat = brent_full[:, :horizon]
    brent_delta = brent_lag10_mat - spot_init["brent_oil"]
    oil_cost_delta_daily = (brent_beta_mwf * is_mwf[None, :]) * brent_delta

    # Lagged 3M rate floating debt service pass-through (21-business-day lag on month-end).
    dtb3_full = np.concatenate(
        [np.broadcast_to(dtb3_history_tail[-21:], (n_paths, 21)), rate_paths], axis=1
    )
    dtb3_lag21_mat = dtb3_full[:, :horizon]
    rate_delta_pct = dtb3_lag21_mat - spot_init["us_3m_yield"]
    # Contractual revolving facility monthly sensitivity ($35M / 12 / 100 = $29,167 per 100 bps).
    monthly_rate_sens = facility_usd / 12.0 / 100.0
    rate_cost_delta_daily = -(monthly_rate_sens * is_month_end[None, :]) * rate_delta_pct

    # Operating cash-flow residual uncertainty calibrated to SARIMAX residual std.
    op_noise_daily = wc_eps * (sarimax_resid_std * np.sqrt(scenario.vol_multiplier))

    total_daily_cf = (
        base_mu_daily_usd[None, :]
        + fx_pnl_daily
        + oil_cost_delta_daily
        + rate_cost_delta_daily
        + op_noise_daily
    )

    cum_cf = np.sum(total_daily_cf, axis=1)
    cum_fx = np.sum(fx_pnl_daily, axis=1)
    cum_oil = np.sum(oil_cost_delta_daily, axis=1)
    cum_rate = np.sum(rate_cost_delta_daily, axis=1)
    cum_op = np.sum(op_noise_daily, axis=1)
    return total_daily_cf, cum_cf, cum_fx, cum_oil, cum_rate, cum_op


def run_monte_carlo_suite(
    treasury_df: pd.DataFrame,
    market_df: pd.DataFrame,
    sarimax_artifacts: SarimaxArtifacts,
    garch_artifacts: GarchArtifacts,
    cfg: PipelineConfig,
) -> MonteCarloArtifacts:
    """Execute 10,000-path Monte Carlo VaR/CVaR stress testing across 30D and 90D horizons."""
    df_t = treasury_df.sort_values("full_date").reset_index(drop=True)
    df_m = market_df.sort_values("full_date").reset_index(drop=True)
    rng = np.random.default_rng(cfg.seed)

    # Estimate empirical residual correlation matrix across the 5 market risk factors.
    std_res = garch_artifacts.standardized_residuals.copy()
    rate_changes = df_m[["full_date", "d_us_3m_bps"]].dropna().copy()
    rate_changes["full_date"] = pd.to_datetime(rate_changes["full_date"])
    rate_s = rate_changes.set_index("full_date")["d_us_3m_bps"]
    rate_z = (rate_s - rate_s.mean()) / max(float(rate_s.std(ddof=1)), 1e-6)
    std_res["us_3m_yield"] = rate_z
    joint_z = std_res[["eur_usd", "gbp_usd", "brent_oil", "gold_usd", "us_3m_yield"]].dropna()
    base_corr = ensure_psd_correlation(joint_z.corr().to_numpy(dtype=float))

    corr_df = pd.DataFrame(
        base_corr,
        index=["eur_usd", "gbp_usd", "brent_oil", "gold_usd", "us_3m_yield"],
        columns=["eur_usd", "gbp_usd", "brent_oil", "gold_usd", "us_3m_yield"],
    ).reset_index(names="factor")

    vasicek_params = _estimate_rate_vasicek_params(df_m["us_3m_yield"].to_numpy(dtype=float))

    # Trailing 252-business-day currency exposure profile for FX translation sensitivity.
    recent_t = df_t.tail(252)
    ccy_exposures_daily = {
        "EUR": float(recent_t["eur_net_ccy"].mean()),
        "GBP": float(recent_t["gbp_net_ccy"].mean()),
        "AED": float(recent_t["aed_net_ccy"].mean()),
        "USD": float(recent_t["usd_net_ccy"].mean()),
    }

    last_row = df_m.iloc[-1]
    spot_init = {
        "eur_usd": float(last_row["eur_usd"]),
        "gbp_usd": float(last_row["gbp_usd"]),
        "usd_aed": float(last_row["usd_aed"]),
        "brent_oil": float(last_row["brent_oil"]),
        "gold_usd": float(last_row["gold_usd"]),
        "us_3m_yield": float(last_row["us_3m_yield"]),
    }

    brent_tail = df_m["brent_oil"].to_numpy(dtype=float)[-20:]
    dtb3_tail = df_m["us_3m_yield"].to_numpy(dtype=float)[-30:]

    fwd = sarimax_artifacts.forward_forecast.sort_values("step_ahead").reset_index(drop=True)
    future_dates_all = pd.DatetimeIndex(pd.to_datetime(fwd["forecast_date"]))
    base_mu_all = fwd["point_forecast_usd"].to_numpy(dtype=float)

    summary_rows: list[dict[str, object]] = []
    path_rows: list[pd.DataFrame] = []
    fan_rows: list[dict[str, object]] = []

    ordered_scenarios = sorted(
        cfg.scenarios, key=lambda s: (0 if s.scenario_id == "BASE_CASE" else 1, s.scenario_id)
    )
    if not ordered_scenarios or ordered_scenarios[0].scenario_id != "BASE_CASE":
        raise ValueError("Scenario list must include BASE_CASE to anchor VaR/CVaR shortfall.")

    for horizon in sorted(cfg.horizons_business_days):
        base_mu_h = base_mu_all[:horizon]
        future_dates_h = future_dates_all[:horizon]
        base_expected_cf: float | None = None

        for scenario in ordered_scenarios:
            daily_cf, cum_cf, cum_fx, cum_oil, cum_rate, cum_op = _simulate_scenario_horizon(
                scenario=scenario,
                horizon=horizon,
                n_paths=cfg.mc_n_paths,
                antithetic=cfg.mc_antithetic,
                base_mu_daily_usd=base_mu_h,
                future_dates=future_dates_h,
                spot_init=spot_init,
                ccy_exposures_daily=ccy_exposures_daily,
                brent_history_tail=brent_tail,
                dtb3_history_tail=dtb3_tail,
                brent_beta_mwf=sarimax_artifacts.brent_sensitivity_usd_per_dollar,
                facility_usd=cfg.revolving_facility_usd,
                sarimax_resid_std=sarimax_artifacts.residual_std_usd,
                garch_artifacts=garch_artifacts,
                vasicek_params=vasicek_params,
                base_corr=base_corr,
                rng=rng,
            )

            if scenario.scenario_id == "BASE_CASE":
                base_expected_cf = float(np.mean(cum_cf))
            assert base_expected_cf is not None

            # Cash-Flow Shortfall (Loss relative to Base Case expected cumulative liquidity).
            shortfall = base_expected_cf - cum_cf
            var_95 = float(np.quantile(shortfall, 0.95))
            var_99 = float(np.quantile(shortfall, 0.99))
            cvar_95 = float(np.mean(shortfall[shortfall >= var_95]))
            cvar_99 = float(np.mean(shortfall[shortfall >= var_99]))

            v99_lo, v99_hi, cv99_lo, cv99_hi = _bootstrap_var_cvar_ci(shortfall, 0.99, rng)

            summary_rows.append(
                {
                    "horizon_days": int(horizon),
                    "scenario_id": scenario.scenario_id,
                    "scenario_name": scenario.scenario_name,
                    "n_paths": int(cfg.mc_n_paths),
                    "base_expected_cf_usd": base_expected_cf,
                    "expected_cf_usd": float(np.mean(cum_cf)),
                    "median_cf_usd": float(np.median(cum_cf)),
                    "std_cf_usd": float(np.std(cum_cf, ddof=1)),
                    "p05_cf_usd": float(np.quantile(cum_cf, 0.05)),
                    "p01_cf_usd": float(np.quantile(cum_cf, 0.01)),
                    "cvar_95_cf_usd": float(np.mean(cum_cf[cum_cf <= np.quantile(cum_cf, 0.05)])),
                    "cvar_99_cf_usd": float(np.mean(cum_cf[cum_cf <= np.quantile(cum_cf, 0.01)])),
                    "var_95_shortfall_usd": var_95,
                    "var_99_shortfall_usd": var_99,
                    "cvar_95_shortfall_usd": cvar_95,
                    "cvar_99_shortfall_usd": cvar_99,
                    "var_99_ci_low_usd": v99_lo,
                    "var_99_ci_high_usd": v99_hi,
                    "cvar_99_ci_low_usd": cv99_lo,
                    "cvar_99_ci_high_usd": cv99_hi,
                    "prob_net_deficit": float(np.mean(cum_cf < 0.0)),
                    "mean_fx_impact_usd": float(np.mean(cum_fx)),
                    "mean_oil_impact_usd": float(np.mean(cum_oil)),
                    "mean_rate_impact_usd": float(np.mean(cum_rate)),
                    "std_op_wc_usd": float(np.std(cum_op, ddof=1)),
                }
            )

            path_rows.append(
                pd.DataFrame(
                    {
                        "horizon_days": int(horizon),
                        "scenario_id": scenario.scenario_id,
                        "path_id": np.arange(1, len(cum_cf) + 1, dtype=int),
                        "cum_cashflow_usd": cum_cf,
                        "shortfall_vs_base_usd": shortfall,
                        "fx_impact_usd": cum_fx,
                        "oil_impact_usd": cum_oil,
                        "rate_impact_usd": cum_rate,
                    }
                )
            )

            # Cumulative path quantiles across forecast steps for fan-chart visualization.
            cum_daily = np.cumsum(daily_cf, axis=1)
            q_mat = np.quantile(cum_daily, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
            for s_idx in range(horizon):
                fan_rows.append(
                    {
                        "horizon_days": int(horizon),
                        "scenario_id": scenario.scenario_id,
                        "step_ahead": int(s_idx + 1),
                        "forecast_date": future_dates_h[s_idx].date(),
                        "cum_p01_usd": float(q_mat[0, s_idx]),
                        "cum_p05_usd": float(q_mat[1, s_idx]),
                        "cum_p25_usd": float(q_mat[2, s_idx]),
                        "cum_p50_usd": float(q_mat[3, s_idx]),
                        "cum_p75_usd": float(q_mat[4, s_idx]),
                        "cum_p95_usd": float(q_mat[5, s_idx]),
                    }
                )

    return MonteCarloArtifacts(
        summary_metrics=pd.DataFrame(summary_rows),
        path_outcomes=pd.concat(path_rows, ignore_index=True),
        sample_fan_paths=pd.DataFrame(fan_rows),
        correlation_matrix=corr_df,
    )
