from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import adfuller, kpss


def _adf_kpss_row(series: pd.Series, name: str, transform: str) -> dict[str, object]:
    s = series.dropna().astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, adf_lags, _, _, _ = adfuller(s, autolag="AIC", result_object=False)
        kpss_stat, kpss_p, kpss_lags, _ = kpss(s, regression="c", nlags="auto")
        lb = acorr_ljungbox(s, lags=[10], return_df=True)
        lb_sq = acorr_ljungbox(s**2, lags=[10], return_df=True)
        arch_stat, arch_p, _, _ = het_arch(s - s.mean(), nlags=5, result_object=False)

    stationary_verdict = (
        "Stationary I(0)" if (adf_p < 0.05 and kpss_p >= 0.05) else "Non-stationary / Borderline"
    )
    return {
        "series_name": name,
        "transformation": transform,
        "n_obs": int(len(s)),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)),
        "adf_stat": float(adf_stat),
        "adf_pvalue": float(adf_p),
        "adf_lags": int(adf_lags),
        "kpss_stat": float(kpss_stat),
        "kpss_pvalue": float(kpss_p),
        "kpss_lags": int(kpss_lags),
        "ljung_box_p10": float(lb["lb_pvalue"].iloc[0]),
        "ljung_box_sq_p10": float(lb_sq["lb_pvalue"].iloc[0]),
        "arch_lm_stat5": float(arch_stat),
        "arch_lm_p5": float(arch_p),
        "stationarity_conclusion": stationary_verdict,
    }


def run_series_diagnostics(
    treasury_df: pd.DataFrame,
    market_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute ADF, KPSS, Ljung-Box, and Engle ARCH-LM tests across treasury & market series."""
    rows = [
        _adf_kpss_row(treasury_df["net_cashflow_usd"], "net_cashflow_usd", "Daily USD Level"),
        _adf_kpss_row(market_df["eur_usd"], "eur_usd", "Spot Level"),
        _adf_kpss_row(market_df["ret_eur_usd"], "ret_eur_usd", "Daily Log Return"),
        _adf_kpss_row(market_df["gbp_usd"], "gbp_usd", "Spot Level"),
        _adf_kpss_row(market_df["ret_gbp_usd"], "ret_gbp_usd", "Daily Log Return"),
        _adf_kpss_row(market_df["brent_oil"], "brent_oil", "Futures Price Level"),
        _adf_kpss_row(market_df["ret_brent_oil"], "ret_brent_oil", "Daily Log Return"),
        _adf_kpss_row(market_df["ret_gold_usd"], "ret_gold_usd", "Daily Log Return"),
        _adf_kpss_row(market_df["us_10y_yield"], "us_10y_yield", "Yield Level (%)"),
        _adf_kpss_row(market_df["d_us_10y_bps"], "d_us_10y_bps", "Daily Yield Change (bps)"),
        _adf_kpss_row(market_df["d_us_3m_bps"], "d_us_3m_bps", "Daily Yield Change (bps)"),
    ]
    return pd.DataFrame(rows)
