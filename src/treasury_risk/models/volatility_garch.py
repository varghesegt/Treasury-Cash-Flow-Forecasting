from __future__ import annotations

from dataclasses import dataclass

from arch import arch_model
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, t as student_t

from treasury_risk.config import PipelineConfig


@dataclass(frozen=True)
class GarchFactorParams:
    factor: str
    omega: float
    alpha: float
    beta: float
    persistence: float
    nu: float
    last_sigma_pct: float
    unconditional_vol_ann_pct: float
    aic_t: float
    aic_normal: float


@dataclass(frozen=True)
class GarchArtifacts:
    factor_params: dict[str, GarchFactorParams]
    params_table: pd.DataFrame
    vol_series: pd.DataFrame
    backtest_summary: pd.DataFrame
    standardized_residuals: pd.DataFrame


def _kupiec_pof_test(exceedances: np.ndarray, alpha_tail: float) -> tuple[float, float, float]:
    """Kupiec (1995) Proportion of Failures likelihood-ratio test for VaR coverage."""
    n = len(exceedances)
    x = int(np.sum(exceedances))
    p_hat = x / max(n, 1)
    if x == 0 or x == n:
        lr = -2.0 * np.log(((1.0 - alpha_tail) ** (n - x)) * (alpha_tail**x) + 1e-15)
    else:
        log_null = (n - x) * np.log(1.0 - alpha_tail) + x * np.log(alpha_tail)
        log_alt = (n - x) * np.log(1.0 - p_hat) + x * np.log(p_hat)
        lr = max(0.0, -2.0 * (log_null - log_alt))
    pval = float(1.0 - chi2.cdf(lr, df=1))
    return float(p_hat), float(lr), pval


def _ewma_variance_pct(ret_pct: np.ndarray, lam: float = 0.94) -> np.ndarray:
    var = np.empty_like(ret_pct, dtype=float)
    init_var = float(np.var(ret_pct[: min(60, len(ret_pct))], ddof=1))
    var[0] = max(init_var, 1e-6)
    for i in range(1, len(ret_pct)):
        var[i] = lam * var[i - 1] + (1.0 - lam) * (ret_pct[i - 1] ** 2)
    return var


def _filter_garch_variance(
    ret_pct: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    init_var: float,
) -> np.ndarray:
    var = np.empty_like(ret_pct, dtype=float)
    var[0] = max(init_var, 1e-8)
    for i in range(1, len(ret_pct)):
        var[i] = omega + alpha * (ret_pct[i - 1] ** 2) + beta * var[i - 1]
    return np.maximum(var, 1e-8)


def _qlike_loss(realized_sq: np.ndarray, pred_var: np.ndarray) -> float:
    safe_var = np.maximum(pred_var, 1e-8)
    return float(np.mean(np.log(safe_var) + realized_sq / safe_var))


def fit_and_validate_garch(
    market_df: pd.DataFrame,
    cfg: PipelineConfig,
) -> GarchArtifacts:
    """Fit GARCH(1,1) Student-t models and run expanding-window QLIKE & Kupiec VaR backtests."""
    factor_col_map = {
        "eur_usd": "ret_eur_usd",
        "gbp_usd": "ret_gbp_usd",
        "brent_oil": "ret_brent_oil",
        "gold_usd": "ret_gold_usd",
    }

    df = market_df.sort_values("full_date").reset_index(drop=True)
    dates = pd.DatetimeIndex(pd.to_datetime(df["full_date"]))

    factor_params: dict[str, GarchFactorParams] = {}
    param_rows: list[dict[str, object]] = []
    vol_rows: list[dict[str, object]] = []
    backtest_rows: list[dict[str, object]] = []
    std_resid_dict: dict[str, pd.Series] = {}

    for factor in cfg.garch_risk_factors:
        ret_col = factor_col_map[factor]
        valid = df[["full_date", ret_col]].dropna().reset_index(drop=True)
        r_dates = pd.DatetimeIndex(pd.to_datetime(valid["full_date"]))
        r_pct = valid[ret_col].to_numpy(dtype=float) * 100.0

        # Expanding-window walk-forward volatility & 1-day VaR evaluation (zero leakage).
        min_tr = min(cfg.walk_forward_min_train, len(r_pct) - 126)
        step = cfg.walk_forward_step
        oos_var_garch = np.full(len(r_pct), np.nan)
        oos_nu = np.full(len(r_pct), np.nan)

        cutoffs = list(range(min_tr, len(r_pct), step))
        for idx, start_oos in enumerate(cutoffs):
            end_oos = cutoffs[idx + 1] if idx + 1 < len(cutoffs) else len(r_pct)
            train_r = r_pct[:start_oos]
            fit_t = arch_model(
                train_r,
                vol="GARCH",
                p=cfg.garch_p,
                q=cfg.garch_q,
                mean="Zero",
                dist="t",
            ).fit(disp="off")
            omega = float(fit_t.params["omega"])
            alpha = float(fit_t.params["alpha[1]"])
            beta = float(fit_t.params["beta[1]"])
            nu = float(fit_t.params.get("nu", 8.0))

            # Propagate conditional variance strictly causally using fold parameters.
            init_var = float(fit_t.conditional_volatility[-1] ** 2)
            prev_r = float(train_r[-1])
            for t_idx in range(start_oos, end_oos):
                v_t = max(1e-8, omega + alpha * (prev_r**2) + beta * init_var)
                oos_var_garch[t_idx] = v_t
                oos_nu[t_idx] = nu
                init_var = v_t
                prev_r = float(r_pct[t_idx])

        ewma_var = _ewma_variance_pct(r_pct, lam=0.94)
        mask = ~np.isnan(oos_var_garch)
        r_oos = r_pct[mask]
        v_garch = oos_var_garch[mask]
        v_ewma = ewma_var[mask]
        nu_oos = oos_nu[mask]
        sig_oos = np.sqrt(v_garch)

        qlike_garch = _qlike_loss(r_oos**2, v_garch)
        qlike_ewma = _qlike_loss(r_oos**2, v_ewma)

        # Unit-variance Student-t left-tail quantiles for 95% and 99% 1-day VaR.
        q95 = student_t.ppf(0.05, df=nu_oos) * np.sqrt((nu_oos - 2.0) / nu_oos)
        q99 = student_t.ppf(0.01, df=nu_oos) * np.sqrt((nu_oos - 2.0) / nu_oos)
        var95_thresh = sig_oos * q95
        var99_thresh = sig_oos * q99

        breach95 = r_oos < var95_thresh
        breach99 = r_oos < var99_thresh
        rate95, lr95, pval95 = _kupiec_pof_test(breach95, 0.05)
        rate99, lr99, pval99 = _kupiec_pof_test(breach99, 0.01)

        # Normal EWMA 99% benchmark for comparison.
        ewma_breach99 = r_oos < (np.sqrt(v_ewma) * norm.ppf(0.01))
        ewma_rate99, _, ewma_pval99 = _kupiec_pof_test(ewma_breach99, 0.01)

        backtest_rows.append(
            {
                "factor": factor,
                "oos_obs": int(len(r_oos)),
                "qlike_garch_t": qlike_garch,
                "qlike_ewma_094": qlike_ewma,
                "var95_breach_rate": rate95,
                "kupiec_lr_95": lr95,
                "kupiec_pval_95": pval95,
                "var99_breach_rate": rate99,
                "kupiec_lr_99": lr99,
                "kupiec_pval_99": pval99,
                "ewma_var99_breach_rate": ewma_rate99,
                "ewma_kupiec_pval_99": ewma_pval99,
            }
        )

        # Full-sample calibrated GARCH(1,1) Student-t vs Normal fit.
        full_t = arch_model(
            r_pct, vol="GARCH", p=cfg.garch_p, q=cfg.garch_q, mean="Zero", dist="t"
        ).fit(disp="off")
        full_norm = arch_model(
            r_pct, vol="GARCH", p=cfg.garch_p, q=cfg.garch_q, mean="Zero", dist="normal"
        ).fit(disp="off")

        omega_f = float(full_t.params["omega"])
        alpha_f = float(full_t.params["alpha[1]"])
        beta_f = float(full_t.params["beta[1]"])
        nu_f = float(full_t.params.get("nu", 8.0))
        pers = alpha_f + beta_f
        uncond_var = omega_f / max(1.0 - pers, 1e-4)
        uncond_ann_vol = float(np.sqrt(uncond_var * 252.0))

        cond_vol_pct = np.asarray(full_t.conditional_volatility, dtype=float)
        last_sigma_pct = float(cond_vol_pct[-1])

        fp = GarchFactorParams(
            factor=factor,
            omega=omega_f,
            alpha=alpha_f,
            beta=beta_f,
            persistence=pers,
            nu=nu_f,
            last_sigma_pct=last_sigma_pct,
            unconditional_vol_ann_pct=uncond_ann_vol,
            aic_t=float(full_t.aic),
            aic_normal=float(full_norm.aic),
        )
        factor_params[factor] = fp
        param_rows.append(
            {
                "factor": factor,
                "omega": omega_f,
                "alpha": alpha_f,
                "beta": beta_f,
                "persistence": pers,
                "nu_dof": nu_f,
                "last_cond_vol_ann_pct": float(last_sigma_pct * np.sqrt(252.0)),
                "unconditional_vol_ann_pct": uncond_ann_vol,
                "aic_student_t": float(full_t.aic),
                "aic_normal": float(full_norm.aic),
            }
        )

        # Collect aligned daily volatility panel and standardized residuals for Cholesky estimation.
        std_res = np.asarray(full_t.std_resid, dtype=float)
        std_resid_dict[factor] = pd.Series(std_res, index=r_dates)

        realized_20d_ann = pd.Series(r_pct).rolling(20).std(ddof=1).to_numpy() * np.sqrt(252.0)
        cond_ann = cond_vol_pct * np.sqrt(252.0)
        ewma_ann = np.sqrt(ewma_var) * np.sqrt(252.0)

        for i in range(len(r_dates)):
            vol_rows.append(
                {
                    "full_date": r_dates[i].date(),
                    "factor": factor,
                    "return_pct": float(r_pct[i]),
                    "garch_cond_vol_ann_pct": float(cond_ann[i]),
                    "ewma_vol_ann_pct": float(ewma_ann[i]),
                    "realized_20d_vol_ann_pct": float(realized_20d_ann[i])
                    if not np.isnan(realized_20d_ann[i])
                    else None,
                    "std_resid": float(std_res[i]),
                }
            )

    std_resid_df = pd.DataFrame(std_resid_dict).dropna()

    return GarchArtifacts(
        factor_params=factor_params,
        params_table=pd.DataFrame(param_rows),
        vol_series=pd.DataFrame(vol_rows),
        backtest_summary=pd.DataFrame(backtest_rows),
        standardized_residuals=std_resid_df,
    )
