import warnings

from arch import arch_model
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, t as student_t
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

import config


# dividing cash flows by 100k keeps SARIMAX optimizer from blowing up
SCALE = 100_000.0


def check_stationarity(treasury_df, market_df):
    series_list = [
        (treasury_df["net_cashflow_usd"], "net_cashflow_usd", "Daily USD"),
        (market_df["eur_usd"], "eur_usd", "Spot Level"),
        (market_df["ret_eur_usd"], "ret_eur_usd", "Log Return"),
        (market_df["gbp_usd"], "gbp_usd", "Spot Level"),
        (market_df["ret_gbp_usd"], "ret_gbp_usd", "Log Return"),
        (market_df["brent_oil"], "brent_oil", "Price Level"),
        (market_df["ret_brent_oil"], "ret_brent_oil", "Log Return"),
        (market_df["ret_gold_usd"], "ret_gold_usd", "Log Return"),
        (market_df["us_10y_yield"], "us_10y_yield", "Yield (%)"),
        (market_df["d_us_10y_bps"], "d_us_10y_bps", "Daily Change (bps)"),
        (market_df["d_us_3m_bps"], "d_us_3m_bps", "Daily Change (bps)"),
    ]

    out = []
    for s, name, tr in series_list:
        vals = s.dropna().astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_stat, adf_p, _, _, _, _ = adfuller(vals, autolag="AIC", result_object=False)
            kpss_stat, kpss_p, _, _ = kpss(vals, regression="c", nlags="auto")
            _, arch_p, _, _ = het_arch(vals - vals.mean(), nlags=5, result_object=False)

        out.append({
            "series_name": name,
            "transform": tr,
            "n_obs": int(len(vals)),
            "adf_stat": float(adf_stat),
            "adf_pvalue": float(adf_p),
            "kpss_stat": float(kpss_stat),
            "kpss_pvalue": float(kpss_p),
            "arch_lm_p5": float(arch_p),
            "verdict": "Stationary" if (adf_p < 0.05 and kpss_p >= 0.05) else "Non-stationary",
        })
    return pd.DataFrame(out)


def make_calendar_features(bday_dates):
    df = pd.DataFrame({"full_date": pd.DatetimeIndex(bday_dates)})
    df["ym"] = df["full_date"].dt.to_period("M")
    df["rk"] = df.groupby("ym").cumcount() + 1
    df["mx"] = df.groupby("ym")["rk"].transform("max")

    payroll_dts = set(df[df["full_date"].dt.day <= 26].groupby("ym")["full_date"].max())
    me = (df["rk"] == df["mx"]).astype(float)

    return pd.DataFrame({
        "is_month_end": me.values,
        "is_quarter_end": (me.astype(bool) & df["full_date"].dt.month.isin([3, 6, 9, 12])).astype(float).values,
        "is_payroll": df["full_date"].isin(payroll_dts).astype(float).values,
        "is_collection_window": ((df["rk"] <= 2) | (df["rk"] >= df["mx"] - 2)).astype(float).values,
        "is_mwf": df["full_date"].dt.day_of_week.isin([0, 2, 4]).astype(float).values,
        "is_q4": df["full_date"].dt.month.isin([10, 11]).astype(float).values,
    }, index=bday_dates)


def make_lagged_exog(brent, dtb3, cal_df, origin_idx, horizon):
    # important: clamp lagged lookups to origin_idx so test fold never peeks into the future
    n_tot = origin_idx + 1 + horizon
    brent_l10 = np.array([brent[min(max(0, s - 10), origin_idx)] for s in range(n_tot)], dtype=float)
    dtb3_l21 = np.array([dtb3[min(max(0, s - 21), origin_idx)] for s in range(n_tot)], dtype=float)

    ex = cal_df.iloc[:n_tot].copy()
    ex["brent_mwf_excess"] = (brent_l10 - 70.0) * ex["is_mwf"]
    ex["rate_monthend"] = dtb3_l21 * ex["is_month_end"]

    tr = ex.iloc[: origin_idx + 1].copy()
    te = ex.iloc[origin_idx + 1 : n_tot].copy()

    # standardize using training slice only
    for col in ("brent_mwf_excess", "rate_monthend"):
        mu = float(tr[col].mean())
        sd = float(tr[col].std(ddof=0)) or 1.0
        tr[col] = (tr[col] - mu) / sd
        te[col] = (te[col] - mu) / sd

    return tr, te


def _fit_sarimax(y_scaled, exog, start_params=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        mod = SARIMAX(
            pd.Series(np.asarray(y_scaled, dtype=float)),
            exog=exog.reset_index(drop=True),
            order=config.SARIMAX_ORDER,
            seasonal_order=config.SARIMAX_SEASONAL,
            trend="c",
            concentrate_scale=True,
        )
        return mod.fit(disp=False, maxiter=120, method="lbfgs", start_params=start_params)


def _ridge(y_tr, x_tr, x_te, alpha=5.0):
    xa = np.hstack([np.ones((len(x_tr), 1)), x_tr])
    xt = np.hstack([np.ones((len(x_te), 1)), x_te])
    pen = np.eye(xa.shape[1]) * alpha
    pen[0, 0] = 0.0
    beta = np.linalg.solve(xa.T @ xa + pen, xa.T @ y_tr)
    sd = float(np.std(y_tr - xa @ beta, ddof=xa.shape[1]))
    return xt @ beta, np.full(len(xt), sd)


def run_sarimax_walk_forward(treasury_df):
    df = treasury_df.sort_values("full_date").reset_index(drop=True)
    dates = pd.DatetimeIndex(pd.to_datetime(df["full_date"]))
    y = df["net_cashflow_usd"].to_numpy(dtype=float)
    brent = df["brent_oil"].to_numpy(dtype=float)
    dtb3 = df["us_3m_yield"].to_numpy(dtype=float)
    cal = make_calendar_features(dates)

    n = len(df)
    horizons = sorted(config.HORIZONS)
    cutoffs = list(range(config.MIN_TRAIN_DAYS - 1, n - min(horizons), config.WF_STEP))

    m_rows = []
    p_rows = []
    last_params = None

    for fold, idx in enumerate(cutoffs, start=1):
        orig_dt = dates[idx].date()
        avail = min(max(horizons), n - 1 - idx)
        t_dates_all = dates[idx + 1 : idx + 1 + avail]
        y_tr = y[: idx + 1]
        y_te_all = y[idx + 1 : idx + 1 + avail]

        tr_ex, te_ex = make_lagged_exog(brent, dtb3, cal, idx, avail)
        fit = _fit_sarimax(y_tr / SCALE, tr_ex, start_params=last_params)
        if fit.mle_retvals.get("converged", False):
            last_params = fit.params.to_numpy(dtype=float)

        fc = fit.get_forecast(steps=avail, exog=te_ex.reset_index(drop=True))
        sar_p = fc.predicted_mean.to_numpy(dtype=float) * SCALE
        sar_se = fc.se_mean.to_numpy(dtype=float) * SCALE

        ridge_p, ridge_se = _ridge(y_tr, tr_ex.to_numpy(), te_ex.to_numpy())
        naive_p = np.resize(y_tr[-5:], avail)
        naive_se = np.full(avail, float(np.std(y_tr[-63:], ddof=1)))
        roll_p = np.full(avail, float(np.mean(y_tr[-21:])))
        roll_se = np.full(avail, float(np.std(y_tr[-63:], ddof=1)))

        models = {
            "SARIMAX": (sar_p, sar_se),
            "Ridge_Macro": (ridge_p, ridge_se),
            "Rolling_Mean_21D": (roll_p, roll_se),
            "Seasonal_Naive_5D": (naive_p, naive_se),
        }

        for h in horizons:
            if avail < h:
                continue
            y_te = y_te_all[:h]
            t_dates = t_dates_all[:h]
            for name, (pf, sf) in models.items():
                pred, se = pf[:h], sf[:h]
                lo, hi = pred - 1.96 * se, pred + 1.96 * se
                err = y_te - pred
                m_rows.append({
                    "horizon_days": h,
                    "fold_id": fold,
                    "origin_date": orig_dt,
                    "test_start_date": t_dates[0].date(),
                    "test_end_date": t_dates[-1].date(),
                    "model_name": name,
                    "daily_rmse_usd": float(np.sqrt(np.mean(err**2))),
                    "daily_mae_usd": float(np.mean(np.abs(err))),
                    "cum_error_usd": float(np.sum(pred) - np.sum(y_te)),
                    "coverage_95": float(np.mean((y_te >= lo) & (y_te <= hi))),
                })
                for s in range(h):
                    p_rows.append({
                        "horizon_days": h,
                        "fold_id": fold,
                        "origin_date": orig_dt,
                        "forecast_date": t_dates[s].date(),
                        "step_ahead": s + 1,
                        "model_name": name,
                        "actual_usd": float(y_te[s]),
                        "predicted_usd": float(pred[s]),
                        "lower_95_usd": float(lo[s]),
                        "upper_95_usd": float(hi[s]),
                    })

    # fit on all history for forward forecast
    max_h = max(horizons)
    last_dt = dates[-1]
    fut_dates = pd.bdate_range(last_dt + pd.offsets.BDay(1), periods=max_h)
    cal_all = make_calendar_features(dates.append(fut_dates))
    tr_full, fut_ex = make_lagged_exog(brent, dtb3, cal_all, n - 1, max_h)

    full_fit = _fit_sarimax(y / SCALE, tr_full, start_params=last_params)
    fwd = full_fit.get_forecast(steps=max_h, exog=fut_ex.reset_index(drop=True))
    fwd_mu = fwd.predicted_mean.to_numpy(dtype=float) * SCALE
    fwd_se = fwd.se_mean.to_numpy(dtype=float) * SCALE

    fwd_rows = []
    for s in range(max_h):
        mu, se = float(fwd_mu[s]), float(fwd_se[s])
        fwd_rows.append({
            "origin_date": last_dt.date(),
            "forecast_date": fut_dates[s].date(),
            "step_ahead": s + 1,
            "point_forecast_usd": mu,
            "se_usd": se,
            "p05_usd": mu - 1.6449 * se,
            "p25_usd": mu - 0.6745 * se,
            "p50_usd": mu,
            "p75_usd": mu + 0.6745 * se,
            "p95_usd": mu + 1.6449 * se,
        })

    # unscale macro betas back into $/day
    brent_l10 = np.array([brent[max(0, i - 10)] for i in range(n)])
    brent_sd = float(np.std((brent_l10 - 70.0) * cal["is_mwf"].to_numpy(), ddof=0)) or 1.0
    brent_beta = (float(full_fit.params.get("brent_mwf_excess", 0.0)) * SCALE) / brent_sd

    dtb3_l21 = np.array([dtb3[max(0, i - 21)] for i in range(n)])
    rate_sd = float(np.std(dtb3_l21 * cal["is_month_end"].to_numpy(), ddof=0)) or 1.0
    rate_beta = (float(full_fit.params.get("rate_monthend", 0.0)) * SCALE) / rate_sd

    resid_sd = float(np.std(full_fit.resid.iloc[10:].to_numpy() * SCALE, ddof=1))

    return {
        "backtest_metrics": pd.DataFrame(m_rows),
        "backtest_predictions": pd.DataFrame(p_rows),
        "forward_forecast": pd.DataFrame(fwd_rows),
        "resid_std_usd": resid_sd,
        "brent_beta_usd": float(brent_beta),
        "summary": {
            "aic": float(full_fit.aic),
            "bic": float(full_fit.bic),
            "resid_std_usd": resid_sd,
            "brent_beta_usd_per_dollar_mwf": float(brent_beta),
            "rate_beta_usd_per_100bps_monthend": float(rate_beta),
        },
    }


def kupiec_test(breaches, alpha_tail):
    n = len(breaches)
    x = int(np.sum(breaches))
    rate = x / max(n, 1)
    if x == 0 or x == n:
        lr = -2.0 * np.log(((1.0 - alpha_tail) ** (n - x)) * (alpha_tail**x) + 1e-15)
    else:
        l0 = (n - x) * np.log(1.0 - alpha_tail) + x * np.log(alpha_tail)
        l1 = (n - x) * np.log(1.0 - rate) + x * np.log(rate)
        lr = max(0.0, -2.0 * (l0 - l1))
    return float(rate), float(1.0 - chi2.cdf(lr, df=1))


def fit_garch_models(market_df):
    col_map = {
        "eur_usd": "ret_eur_usd",
        "gbp_usd": "ret_gbp_usd",
        "brent_oil": "ret_brent_oil",
        "gold_usd": "ret_gold_usd",
    }

    df = market_df.sort_values("full_date").reset_index(drop=True)
    params_dict = {}
    p_rows, v_rows, bt_rows = [], [], []
    std_res_map = {}

    for factor in config.GARCH_FACTORS:
        sub = df[["full_date", col_map[factor]]].dropna().reset_index(drop=True)
        dts = pd.DatetimeIndex(pd.to_datetime(sub["full_date"]))
        r_pct = sub[col_map[factor]].to_numpy(dtype=float) * 100.0

        # expanding walk-forward 1-day VaR check
        min_tr = min(config.MIN_TRAIN_DAYS, len(r_pct) - 126)
        cutoffs = list(range(min_tr, len(r_pct), config.WF_STEP))
        oos_var = np.full(len(r_pct), np.nan)
        oos_nu = np.full(len(r_pct), np.nan)

        for idx, start_oos in enumerate(cutoffs):
            end_oos = cutoffs[idx + 1] if idx + 1 < len(cutoffs) else len(r_pct)
            tr_r = r_pct[:start_oos]
            res = arch_model(tr_r, vol="GARCH", p=1, q=1, mean="Zero", dist="t").fit(disp="off")
            w, a, b = float(res.params["omega"]), float(res.params["alpha[1]"]), float(res.params["beta[1]"])
            nu = float(res.params.get("nu", 8.0))

            v_prev = float(res.conditional_volatility[-1] ** 2)
            r_prev = float(tr_r[-1])
            for t_i in range(start_oos, end_oos):
                v_t = max(1e-8, w + a * (r_prev**2) + b * v_prev)
                oos_var[t_i] = v_t
                oos_nu[t_i] = nu
                v_prev, r_prev = v_t, float(r_pct[t_i])

        # simple EWMA (0.94) baseline
        ewma_var = np.empty_like(r_pct)
        ewma_var[0] = max(float(np.var(r_pct[:60], ddof=1)), 1e-6)
        for i in range(1, len(r_pct)):
            ewma_var[i] = 0.94 * ewma_var[i - 1] + 0.06 * (r_pct[i - 1] ** 2)

        mask = ~np.isnan(oos_var)
        r_oos, sig_g, nu_oos = r_pct[mask], np.sqrt(oos_var[mask]), oos_nu[mask]
        sig_e = np.sqrt(ewma_var[mask])

        q95 = student_t.ppf(0.05, df=nu_oos) * np.sqrt((nu_oos - 2.0) / nu_oos)
        q99 = student_t.ppf(0.01, df=nu_oos) * np.sqrt((nu_oos - 2.0) / nu_oos)

        r95, p95 = kupiec_test(r_oos < sig_g * q95, 0.05)
        r99, p99 = kupiec_test(r_oos < sig_g * q99, 0.01)
        e_r99, e_p99 = kupiec_test(r_oos < sig_e * norm.ppf(0.01), 0.01)

        bt_rows.append({
            "factor": factor,
            "oos_days": int(len(r_oos)),
            "garch_var95_breach": r95,
            "garch_kupiec_p95": p95,
            "garch_var99_breach": r99,
            "garch_kupiec_p99": p99,
            "ewma_var99_breach": e_r99,
            "ewma_kupiec_p99": e_p99,
        })

        # full sample fit (student-t beats normal AIC cleanly on all 4)
        ft = arch_model(r_pct, vol="GARCH", p=1, q=1, mean="Zero", dist="t").fit(disp="off")
        fn = arch_model(r_pct, vol="GARCH", p=1, q=1, mean="Zero", dist="normal").fit(disp="off")

        wf, af, bf = float(ft.params["omega"]), float(ft.params["alpha[1]"]), float(ft.params["beta[1]"])
        nuf = float(ft.params.get("nu", 8.0))
        cvol = np.asarray(ft.conditional_volatility, dtype=float)
        last_sig = float(cvol[-1])

        params_dict[factor] = {
            "omega": wf, "alpha": af, "beta": bf,
            "persistence": af + bf, "nu": nuf, "last_sigma_pct": last_sig,
        }
        p_rows.append({
            "factor": factor,
            "omega": wf, "alpha": af, "beta": bf,
            "persistence": af + bf,
            "nu_dof": nuf,
            "last_vol_ann_pct": float(last_sig * np.sqrt(252.0)),
            "aic_t": float(ft.aic),
            "aic_normal": float(fn.aic),
        })

        sres = np.asarray(ft.std_resid, dtype=float)
        std_res_map[factor] = pd.Series(sres, index=dts)

        r20 = pd.Series(r_pct).rolling(20).std(ddof=1).to_numpy() * np.sqrt(252.0)
        g_ann = cvol * np.sqrt(252.0)
        e_ann = np.sqrt(ewma_var) * np.sqrt(252.0)

        for i in range(len(dts)):
            v_rows.append({
                "full_date": dts[i].date(),
                "factor": factor,
                "return_pct": float(r_pct[i]),
                "garch_vol_ann_pct": float(g_ann[i]),
                "ewma_vol_ann_pct": float(e_ann[i]),
                "realized_20d_ann_pct": float(r20[i]) if not np.isnan(r20[i]) else None,
            })

    return {
        "factor_params": params_dict,
        "params_table": pd.DataFrame(p_rows),
        "vol_series": pd.DataFrame(v_rows),
        "backtest": pd.DataFrame(bt_rows),
        "std_residuals": pd.DataFrame(std_res_map).dropna(),
    }
