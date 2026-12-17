import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

import config
from src.forecasting import make_calendar_features


def fix_psd_correlation(corr, min_eig=1e-4):
    # nudge tiny/negative eigenvalues up so cholesky decomposition doesn't crash
    sym = 0.5 * (corr + corr.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, min_eig)
    psd = (vecs * vals) @ vecs.T
    d = np.sqrt(np.diag(psd))
    out = psd / np.outer(d, d)
    np.fill_diagonal(out, 1.0)
    return out


def stress_correlation(corr, stress_w):
    if stress_w <= 0.0:
        return fix_psd_correlation(corr)
    n = corr.shape[0]
    crisis = np.full((n, n), 0.70)
    np.fill_diagonal(crisis, 1.0)
    signs = np.where(corr < -0.15, -1.0, 1.0)
    np.fill_diagonal(signs, 1.0)
    return fix_psd_correlation((1.0 - stress_w) * corr + stress_w * (crisis * signs))


def fit_rate_ar1(rates):
    # simple Vasicek / AR(1) mean-reversion fit on US 3M yield
    r_prev = rates[:-1]
    dr = np.diff(rates)
    X = np.column_stack([np.ones_like(r_prev), r_prev])
    a, b = np.linalg.lstsq(X, dr, rcond=None)[0]
    kappa = float(np.clip(-b, 0.002, 0.05))
    theta = float(np.clip(a / kappa, 0.5, 8.0))
    sigma = float(np.std(dr - (a + b * r_prev), ddof=2))
    return kappa, theta, sigma


def simulate_paths(
    scen, horizon, n_paths, base_mu, future_dates,
    spot, exposures, brent_tail, dtb3_tail,
    brent_beta, sarimax_resid_std, garch_params, rate_params, base_corr, rng,
):
    factors = ["eur_usd", "gbp_usd", "brent_oil", "gold_usd", "us_3m_yield"]
    chol = np.linalg.cholesky(stress_correlation(base_corr, scen["corr_stress"]))

    z_corr = rng.standard_normal((n_paths, horizon, len(factors))) @ chol.T
    wc_eps = rng.standard_normal((n_paths, horizon))

    cal = make_calendar_features(future_dates[:horizon])
    is_mwf = cal["is_mwf"].to_numpy(dtype=float)
    is_me = cal["is_month_end"].to_numpy(dtype=float)

    # FX + commodities using GARCH(1,1) Student-t shocks
    spot_paths = {}
    for idx, fname in enumerate(["eur_usd", "gbp_usd", "brent_oil", "gold_usd"]):
        p = garch_params[fname]
        u = np.clip(norm.cdf(z_corr[:, :, idx]), 1e-7, 1.0 - 1e-7)
        t_draws = np.clip(student_t.ppf(u, df=p["nu"]) * np.sqrt((p["nu"] - 2.0) / p["nu"]), -6.5, 6.5)

        s0 = spot[fname]
        if fname in ("eur_usd", "gbp_usd"):
            s_curr = np.full(n_paths, s0 * (1.0 + scen["fx_shock_pct"]))
        elif fname == "brent_oil":
            s_curr = np.full(n_paths, s0 * (1.0 + scen["oil_shock_pct"]))
        else:
            s_curr = np.full(n_paths, s0)

        var_curr = np.full(n_paths, (p["last_sigma_pct"] * scen["vol_mult"]) ** 2)
        w_s = p["omega"] * (scen["vol_mult"] ** 2)
        paths = np.empty((n_paths, horizon), dtype=float)

        for t in range(horizon):
            sig_pct = np.sqrt(np.maximum(var_curr, 1e-8))
            sig_dec = sig_pct / 100.0
            # -0.5 * sigma^2 keeps geometric brownian / garch expectation centered at spot
            s_curr = s_curr * np.exp(-0.5 * (sig_dec**2) + sig_dec * t_draws[:, t])
            paths[:, t] = s_curr
            ret_pct = sig_pct * t_draws[:, t]
            var_curr = w_s + p["alpha"] * (ret_pct**2) + p["beta"] * var_curr

        spot_paths[fname] = paths

    # Vasicek short rate path
    kappa, theta, sig_r = rate_params
    r_shift = scen["rate_shock_bps"] / 100.0
    r_curr = np.full(n_paths, max(0.05, spot["us_3m_yield"] + r_shift))
    theta_s = max(0.05, theta + r_shift)
    rate_paths = np.empty((n_paths, horizon), dtype=float)
    for t in range(horizon):
        r_curr = np.maximum(0.05, r_curr + kappa * (theta_s - r_curr) + (sig_r * scen["vol_mult"]) * z_corr[:, t, 4])
        rate_paths[:, t] = r_curr

    # USD/AED stays pegged near 3.6725 unless de-peg tail scenario is active
    aed0 = spot["usd_aed"]
    aed_target = aed0 * (1.0 + scen["aed_depeg_pct"])
    aed_curr = np.full(n_paths, aed_target)
    aed_vol = 0.0004 * (5.0 if scen["aed_depeg_pct"] > 0 else 1.0)
    aed_paths = np.empty((n_paths, horizon), dtype=float)
    for t in range(horizon):
        aed_curr = aed_curr + 0.25 * (aed_target - aed_curr) + aed_vol * rng.standard_normal(n_paths)
        aed_paths[:, t] = np.clip(aed_curr, 3.55, 4.10)

    # convert simulated market moves into USD cash-flow P&L
    fx_pnl = (
        exposures["EUR"] * (spot_paths["eur_usd"] - spot["eur_usd"])
        + exposures["GBP"] * (spot_paths["gbp_usd"] - spot["gbp_usd"])
        + exposures["AED"] * ((1.0 / aed_paths) - (1.0 / aed0))
    )

    brent_all = np.concatenate([np.broadcast_to(brent_tail[-10:], (n_paths, 10)), spot_paths["brent_oil"]], axis=1)
    oil_pnl = (brent_beta * is_mwf[None, :]) * (brent_all[:, :horizon] - spot["brent_oil"])

    dtb3_all = np.concatenate([np.broadcast_to(dtb3_tail[-21:], (n_paths, 21)), rate_paths], axis=1)
    monthly_rate_sens = config.RCF_LIMIT_USD / 12.0 / 100.0
    rate_pnl = -(monthly_rate_sens * is_me[None, :]) * (dtb3_all[:, :horizon] - spot["us_3m_yield"])

    op_noise = wc_eps * (sarimax_resid_std * np.sqrt(scen["vol_mult"]))
    daily_cf = base_mu[None, :] + fx_pnl + oil_pnl + rate_pnl + op_noise

    return daily_cf, np.sum(daily_cf, axis=1), np.sum(fx_pnl, axis=1), np.sum(oil_pnl, axis=1), np.sum(rate_pnl, axis=1)


def run_monte_carlo(treasury_df, market_df, sarimax_res, garch_res):
    df_t = treasury_df.sort_values("full_date").reset_index(drop=True)
    df_m = market_df.sort_values("full_date").reset_index(drop=True)
    rng = np.random.default_rng(config.SEED)

    std_res = garch_res["std_residuals"].copy()
    r_chg = df_m[["full_date", "d_us_3m_bps"]].dropna().copy()
    r_chg["full_date"] = pd.to_datetime(r_chg["full_date"])
    r_s = r_chg.set_index("full_date")["d_us_3m_bps"]
    std_res["us_3m_yield"] = (r_s - r_s.mean()) / float(r_s.std(ddof=1))
    joint = std_res[["eur_usd", "gbp_usd", "brent_oil", "gold_usd", "us_3m_yield"]].dropna()
    base_corr = fix_psd_correlation(joint.corr().to_numpy(dtype=float))

    corr_df = pd.DataFrame(
        base_corr,
        index=["eur_usd", "gbp_usd", "brent_oil", "gold_usd", "us_3m_yield"],
        columns=["eur_usd", "gbp_usd", "brent_oil", "gold_usd", "us_3m_yield"],
    ).reset_index(names="factor")

    rate_params = fit_rate_ar1(df_m["us_3m_yield"].to_numpy(dtype=float))

    recent = df_t.tail(252)
    exposures = {
        "EUR": float(recent["eur_net_ccy"].mean()),
        "GBP": float(recent["gbp_net_ccy"].mean()),
        "AED": float(recent["aed_net_ccy"].mean()),
    }

    last = df_m.iloc[-1]
    spot = {
        "eur_usd": float(last["eur_usd"]),
        "gbp_usd": float(last["gbp_usd"]),
        "usd_aed": float(last["usd_aed"]),
        "brent_oil": float(last["brent_oil"]),
        "gold_usd": float(last["gold_usd"]),
        "us_3m_yield": float(last["us_3m_yield"]),
    }

    brent_tail = df_m["brent_oil"].to_numpy(dtype=float)[-20:]
    dtb3_tail = df_m["us_3m_yield"].to_numpy(dtype=float)[-30:]

    fwd = sarimax_res["forward_forecast"].sort_values("step_ahead").reset_index(drop=True)
    fut_dates = pd.DatetimeIndex(pd.to_datetime(fwd["forecast_date"]))
    base_mu_all = fwd["point_forecast_usd"].to_numpy(dtype=float)

    sum_rows, path_dfs, fan_rows = [], [], []

    for h in sorted(config.HORIZONS):
        base_mu_h = base_mu_all[:h]
        fut_h = fut_dates[:h]
        base_exp = None

        for scen in config.SCENARIOS:
            daily_cf, cum_cf, cum_fx, cum_oil, cum_rate = simulate_paths(
                scen, h, config.N_PATHS, base_mu_h, fut_h, spot, exposures,
                brent_tail, dtb3_tail, sarimax_res["brent_beta_usd"],
                sarimax_res["resid_std_usd"], garch_res["factor_params"],
                rate_params, base_corr, rng,
            )

            if scen["scenario_id"] == "BASE_CASE":
                base_exp = float(np.mean(cum_cf))

            shortfall = base_exp - cum_cf
            v95 = float(np.quantile(shortfall, 0.95))
            v99 = float(np.quantile(shortfall, 0.99))
            cv95 = float(np.mean(shortfall[shortfall >= v95]))
            cv99 = float(np.mean(shortfall[shortfall >= v99]))

            sum_rows.append({
                "horizon_days": h,
                "scenario_id": scen["scenario_id"],
                "scenario_name": scen["scenario_name"],
                "n_paths": config.N_PATHS,
                "base_expected_cf_usd": base_exp,
                "expected_cf_usd": float(np.mean(cum_cf)),
                "median_cf_usd": float(np.median(cum_cf)),
                "p05_cf_usd": float(np.quantile(cum_cf, 0.05)),
                "p01_cf_usd": float(np.quantile(cum_cf, 0.01)),
                "var_95_shortfall_usd": v95,
                "var_99_shortfall_usd": v99,
                "cvar_95_shortfall_usd": cv95,
                "cvar_99_shortfall_usd": cv99,
                "prob_net_deficit": float(np.mean(cum_cf < 0.0)),
                "mean_fx_impact_usd": float(np.mean(cum_fx)),
                "mean_oil_impact_usd": float(np.mean(cum_oil)),
                "mean_rate_impact_usd": float(np.mean(cum_rate)),
            })

            path_dfs.append(pd.DataFrame({
                "horizon_days": h,
                "scenario_id": scen["scenario_id"],
                "path_id": np.arange(1, len(cum_cf) + 1),
                "cum_cashflow_usd": cum_cf,
                "shortfall_vs_base_usd": shortfall,
            }))

            cum_daily = np.cumsum(daily_cf, axis=1)
            q = np.quantile(cum_daily, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
            for s in range(h):
                fan_rows.append({
                    "horizon_days": h,
                    "scenario_id": scen["scenario_id"],
                    "step_ahead": s + 1,
                    "forecast_date": fut_h[s].date(),
                    "cum_p01_usd": float(q[0, s]),
                    "cum_p05_usd": float(q[1, s]),
                    "cum_p25_usd": float(q[2, s]),
                    "cum_p50_usd": float(q[3, s]),
                    "cum_p75_usd": float(q[4, s]),
                    "cum_p95_usd": float(q[5, s]),
                })

    return {
        "summary": pd.DataFrame(sum_rows),
        "paths": pd.concat(path_dfs, ignore_index=True),
        "fan": pd.DataFrame(fan_rows),
        "correlation": corr_df,
    }
