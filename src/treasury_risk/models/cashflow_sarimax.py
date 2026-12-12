from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from treasury_risk.config import PipelineConfig


SCALE_USD = 100_000.0  # Scale $100k units for numerical stability in state-space MLE.


@dataclass(frozen=True)
class SarimaxArtifacts:
    backtest_metrics: pd.DataFrame
    backtest_predictions: pd.DataFrame
    forward_forecast: pd.DataFrame
    residual_std_usd: float
    brent_sensitivity_usd_per_dollar: float
    rate_sensitivity_usd_per_100bps_month: float
    model_summary_stats: dict[str, float]


def build_calendar_exog(bday_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Build deterministic treasury calendar indicators known ahead of time for any business-day index."""
    df = pd.DataFrame({"full_date": pd.DatetimeIndex(bday_dates)})
    df["ym"] = df["full_date"].dt.to_period("M")
    df["rank_m"] = df.groupby("ym").cumcount() + 1
    df["max_m"] = df.groupby("ym")["rank_m"].transform("max")

    payroll_dates = set(df[df["full_date"].dt.day <= 26].groupby("ym")["full_date"].max())

    is_month_end = (df["rank_m"] == df["max_m"]).astype(float)
    is_quarter_end = (is_month_end.astype(bool) & df["full_date"].dt.month.isin([3, 6, 9, 12])).astype(float)
    is_payroll = df["full_date"].isin(payroll_dates).astype(float)
    is_collection = ((df["rank_m"] <= 2) | (df["rank_m"] >= df["max_m"] - 2)).astype(float)
    is_mwf = df["full_date"].dt.day_of_week.isin([0, 2, 4]).astype(float)
    is_q4 = df["full_date"].dt.month.isin([10, 11]).astype(float)

    # Omit complementary Tue/Thu dummy to avoid exact collinearity with SARIMAX intercept.
    return pd.DataFrame(
        {
            "is_month_end": is_month_end.values,
            "is_quarter_end": is_quarter_end.values,
            "is_payroll": is_payroll.values,
            "is_collection_window": is_collection.values,
            "is_mwf": is_mwf.values,
            "is_q4": is_q4.values,
        },
        index=bday_dates,
    )


def _build_causal_macro_exog(
    brent_history: np.ndarray,
    dtb3_history: np.ndarray,
    cal_full: pd.DataFrame,
    origin_idx: int,
    horizon: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct strictly leak-free train and test exogenous matrices at walk-forward origin."""
    total_len = origin_idx + 1 + horizon
    brent_l10 = np.empty(total_len, dtype=float)
    dtb3_l21 = np.empty(total_len, dtype=float)

    for s in range(total_len):
        b_src = min(max(0, s - 10), origin_idx)
        r_src = min(max(0, s - 21), origin_idx)
        brent_l10[s] = brent_history[b_src]
        dtb3_l21[s] = dtb3_history[r_src]

    cal_slice = cal_full.iloc[:total_len].copy()
    exog = cal_slice.copy()
    exog["brent_mwf_excess"] = (brent_l10 - 70.0) * exog["is_mwf"]
    exog["rate_monthend"] = dtb3_l21 * exog["is_month_end"]

    train_exog = exog.iloc[: origin_idx + 1].copy()
    test_exog = exog.iloc[origin_idx + 1 : total_len].copy()

    # Standardize continuous macro regressors using training-fold moments only.
    for col in ("brent_mwf_excess", "rate_monthend"):
        mu = float(train_exog[col].mean())
        sd = float(train_exog[col].std(ddof=0))
        sd = sd if sd > 1e-8 else 1.0
        train_exog[col] = (train_exog[col] - mu) / sd
        test_exog[col] = (test_exog[col] - mu) / sd

    return train_exog, test_exog


def _fit_sarimax(
    y_scaled: pd.Series,
    exog: pd.DataFrame,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    start_params: np.ndarray | None = None,
):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        y_num = pd.Series(y_scaled.to_numpy(dtype=float), index=pd.RangeIndex(len(y_scaled)))
        ex_num = exog.reset_index(drop=True)
        model = SARIMAX(
            endog=y_num,
            exog=ex_num,
            order=order,
            seasonal_order=seasonal_order,
            trend="c",
            concentrate_scale=True,
        )
        res = model.fit(disp=False, maxiter=120, method="lbfgs", start_params=start_params)
    return res


def _fit_ridge_exog(
    y_train: np.ndarray,
    x_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form Ridge regression benchmark with unpenalized intercept."""
    ones_tr = np.ones((x_train.shape[0], 1))
    ones_te = np.ones((x_test.shape[0], 1))
    xa = np.hstack([ones_tr, x_train])
    xt = np.hstack([ones_te, x_test])
    reg = np.eye(xa.shape[1]) * alpha
    reg[0, 0] = 0.0
    beta = np.linalg.solve(xa.T @ xa + reg, xa.T @ y_train)
    pred_tr = xa @ beta
    pred_te = xt @ beta
    resid_std = float(np.std(y_train - pred_tr, ddof=xa.shape[1]))
    return pred_te, np.full(len(pred_te), resid_std)


def _seasonal_naive_5d(y_train: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    cycle = y_train[-5:]
    preds = np.resize(cycle, horizon)
    resid_std = float(np.std(y_train[-63:], ddof=1))
    return preds, np.full(horizon, resid_std)


def _rolling_mean_21d(y_train: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    mu = float(np.mean(y_train[-21:]))
    sd = float(np.std(y_train[-63:], ddof=1))
    return np.full(horizon, mu), np.full(horizon, sd)


def run_walk_forward_sarimax(
    treasury_df: pd.DataFrame,
    cfg: PipelineConfig,
) -> SarimaxArtifacts:
    """Execute expanding-window walk-forward CV across 30D/90D horizons and fit forward model."""
    df = treasury_df.sort_values("full_date").reset_index(drop=True)
    dates = pd.DatetimeIndex(pd.to_datetime(df["full_date"]))
    y_usd = df["net_cashflow_usd"].to_numpy(dtype=float)
    brent = df["brent_oil"].to_numpy(dtype=float)
    dtb3 = df["us_3m_yield"].to_numpy(dtype=float)
    cal_full = build_calendar_exog(dates)

    n = len(df)
    metric_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []

    horizons = sorted(cfg.horizons_business_days)
    min_h = min(horizons)
    cutoffs = list(range(cfg.walk_forward_min_train - 1, n - min_h, cfg.walk_forward_step))
    prev_params: np.ndarray | None = None

    for fold_idx, origin_idx in enumerate(cutoffs, start=1):
        origin_date = dates[origin_idx].date()
        avail_h = min(max(horizons), n - 1 - origin_idx)
        test_dates_max = dates[origin_idx + 1 : origin_idx + 1 + avail_h]
        y_train = y_usd[: origin_idx + 1]
        y_test_max = y_usd[origin_idx + 1 : origin_idx + 1 + avail_h]

        train_exog, test_exog_max = _build_causal_macro_exog(
            brent_history=brent,
            dtb3_history=dtb3,
            cal_full=cal_full,
            origin_idx=origin_idx,
            horizon=avail_h,
        )

        y_train_s = pd.Series(y_train / SCALE_USD, index=dates[: origin_idx + 1])
        sarimax_res = _fit_sarimax(
            y_train_s,
            train_exog,
            cfg.sarimax_order,
            cfg.sarimax_seasonal_order,
            start_params=prev_params,
        )
        if bool(sarimax_res.mle_retvals.get("converged", False)):
            prev_params = sarimax_res.params.to_numpy(dtype=float)
        fc = sarimax_res.get_forecast(steps=avail_h, exog=test_exog_max.reset_index(drop=True))
        sar_pred_max = fc.predicted_mean.to_numpy(dtype=float) * SCALE_USD
        sar_se_max = fc.se_mean.to_numpy(dtype=float) * SCALE_USD

        ridge_pred_max, ridge_se_max = _fit_ridge_exog(
            y_train, train_exog.to_numpy(dtype=float), test_exog_max.to_numpy(dtype=float)
        )
        snaive_pred_max, snaive_se_max = _seasonal_naive_5d(y_train, avail_h)
        rmean_pred_max, rmean_se_max = _rolling_mean_21d(y_train, avail_h)

        models_max = {
            "SARIMAX": (sar_pred_max, sar_se_max),
            "Ridge_Macro": (ridge_pred_max, ridge_se_max),
            "Seasonal_Naive_5D": (snaive_pred_max, snaive_se_max),
            "Rolling_Mean_21D": (rmean_pred_max, rmean_se_max),
        }

        for horizon in horizons:
            if avail_h < horizon:
                continue
            y_test = y_test_max[:horizon]
            test_dates = test_dates_max[:horizon]

            for model_name, (pred_full, se_full) in models_max.items():
                pred = pred_full[:horizon]
                se = se_full[:horizon]
                lower_95 = pred - 1.959964 * se
                upper_95 = pred + 1.959964 * se
                err = y_test - pred
                rmse = float(np.sqrt(np.mean(err**2)))
                mae = float(np.mean(np.abs(err)))
                cum_actual = float(np.sum(y_test))
                cum_pred = float(np.sum(pred))
                cum_err = cum_pred - cum_actual
                cov95 = float(np.mean((y_test >= lower_95) & (y_test <= upper_95)))

                metric_rows.append(
                    {
                        "horizon_days": int(horizon),
                        "fold_id": int(fold_idx),
                        "origin_date": origin_date,
                        "test_start_date": test_dates[0].date(),
                        "test_end_date": test_dates[-1].date(),
                        "model_name": model_name,
                        "daily_rmse_usd": rmse,
                        "daily_mae_usd": mae,
                        "cum_actual_usd": cum_actual,
                        "cum_pred_usd": cum_pred,
                        "cum_error_usd": cum_err,
                        "coverage_95": cov95,
                    }
                )

                for h_step in range(horizon):
                    pred_rows.append(
                        {
                            "horizon_days": int(horizon),
                            "fold_id": int(fold_idx),
                            "origin_date": origin_date,
                            "forecast_date": test_dates[h_step].date(),
                            "step_ahead": int(h_step + 1),
                            "model_name": model_name,
                            "actual_usd": float(y_test[h_step]),
                            "predicted_usd": float(pred[h_step]),
                            "lower_95_usd": float(lower_95[h_step]),
                            "upper_95_usd": float(upper_95[h_step]),
                        }
                    )

    # Full-sample SARIMAX fit for forward 30D / 90D projection and macro sensitivity extraction.
    max_h = max(cfg.horizons_business_days)
    last_date = dates[-1]
    future_dates = pd.bdate_range(start=last_date + pd.offsets.BDay(1), periods=max_h)
    combined_dates = dates.append(future_dates)
    cal_combined = build_calendar_exog(combined_dates)

    train_exog_full, future_exog = _build_causal_macro_exog(
        brent_history=brent,
        dtb3_history=dtb3,
        cal_full=cal_combined,
        origin_idx=n - 1,
        horizon=max_h,
    )

    # Track unscaled macro regressor stds so SARIMAX coefficients map directly to dollar shocks.
    brent_l10_full = np.array([brent[max(0, i - 10)] for i in range(n)])
    dtb3_l21_full = np.array([dtb3[max(0, i - 21)] for i in range(n)])
    raw_brent_mwf = (brent_l10_full - 70.0) * cal_full["is_mwf"].to_numpy()
    raw_rate_me = dtb3_l21_full * cal_full["is_month_end"].to_numpy()
    std_brent_mwf = float(np.std(raw_brent_mwf, ddof=0)) or 1.0
    std_rate_me = float(np.std(raw_rate_me, ddof=0)) or 1.0

    y_full_s = pd.Series(y_usd / SCALE_USD, index=dates)
    full_res = _fit_sarimax(
        y_full_s,
        train_exog_full,
        cfg.sarimax_order,
        cfg.sarimax_seasonal_order,
        start_params=prev_params,
    )
    fwd_fc = full_res.get_forecast(steps=max_h, exog=future_exog.reset_index(drop=True))
    fwd_mean = fwd_fc.predicted_mean.to_numpy(dtype=float) * SCALE_USD
    fwd_se = fwd_fc.se_mean.to_numpy(dtype=float) * SCALE_USD

    z_map = {
        "p05_usd": -1.644854,
        "p25_usd": -0.674490,
        "p50_usd": 0.0,
        "p75_usd": 0.674490,
        "p95_usd": 1.644854,
    }
    fwd_rows: list[dict[str, object]] = []
    for step_i in range(max_h):
        mu_i = float(fwd_mean[step_i])
        se_i = float(fwd_se[step_i])
        row: dict[str, object] = {
            "origin_date": last_date.date(),
            "forecast_date": future_dates[step_i].date(),
            "step_ahead": int(step_i + 1),
            "point_forecast_usd": mu_i,
            "se_usd": se_i,
            "within_30d": step_i < 30,
            "within_90d": step_i < 90,
        }
        for col, z in z_map.items():
            row[col] = mu_i + z * se_i
        fwd_rows.append(row)

    beta_brent_scaled = float(full_res.params.get("brent_mwf_excess", 0.0)) * SCALE_USD
    beta_rate_scaled = float(full_res.params.get("rate_monthend", 0.0)) * SCALE_USD
    brent_sens = beta_brent_scaled / std_brent_mwf
    rate_sens_100bps = (beta_rate_scaled / std_rate_me) * 1.0  # per 1.00% = 100 bps rate move

    resid_std_usd = float(np.std(full_res.resid.iloc[10:].to_numpy(dtype=float) * SCALE_USD, ddof=1))

    summary_stats = {
        "aic": float(full_res.aic),
        "bic": float(full_res.bic),
        "log_likelihood": float(full_res.llf),
        "resid_std_usd": resid_std_usd,
        "brent_beta_usd_per_dollar_mwf": float(brent_sens),
        "rate_beta_usd_per_100bps_monthend": float(rate_sens_100bps),
    }

    return SarimaxArtifacts(
        backtest_metrics=pd.DataFrame(metric_rows),
        backtest_predictions=pd.DataFrame(pred_rows),
        forward_forecast=pd.DataFrame(fwd_rows),
        residual_std_usd=resid_std_usd,
        brent_sensitivity_usd_per_dollar=float(brent_sens),
        rate_sensitivity_usd_per_100bps_month=float(rate_sens_100bps),
        model_summary_stats=summary_stats,
    )
