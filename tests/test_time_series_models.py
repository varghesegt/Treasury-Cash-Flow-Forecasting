from __future__ import annotations

import numpy as np
import pandas as pd

from treasury_risk.config import load_config
from treasury_risk.db import connect_warehouse
from treasury_risk.models.cashflow_sarimax import _build_causal_macro_exog, build_calendar_exog
from treasury_risk.models.volatility_garch import _kupiec_pof_test


def test_causal_macro_exog_has_zero_future_leakage() -> None:
    dates = pd.bdate_range("2024-01-01", periods=120)
    cal = build_calendar_exog(dates)
    rng = np.random.default_rng(123)
    brent = 75.0 + np.cumsum(rng.normal(0, 1.0, size=120))
    dtb3 = 4.5 + np.cumsum(rng.normal(0, 0.03, size=120))

    origin_idx = 70
    horizon = 30
    tr_clean, te_clean = _build_causal_macro_exog(brent, dtb3, cal, origin_idx, horizon)

    # Corrupt all observations strictly after origin_idx; causal matrix must remain identical.
    brent_corrupt = brent.copy()
    dtb3_corrupt = dtb3.copy()
    brent_corrupt[origin_idx + 1 :] = 9999.0
    dtb3_corrupt[origin_idx + 1 :] = 99.0
    tr_corrupt, te_corrupt = _build_causal_macro_exog(
        brent_corrupt, dtb3_corrupt, cal, origin_idx, horizon
    )

    pd.testing.assert_frame_equal(tr_clean, tr_corrupt)
    pd.testing.assert_frame_equal(te_clean, te_corrupt)


def test_kupiec_pof_calibration_discrimination() -> None:
    good_exceed = np.zeros(1000, dtype=bool)
    good_exceed[:10] = True
    rate_ok, _, p_ok = _kupiec_pof_test(good_exceed, alpha_tail=0.01)
    assert rate_ok == 0.01
    assert p_ok > 0.90

    bad_exceed = np.zeros(1000, dtype=bool)
    bad_exceed[:40] = True
    rate_bad, _, p_bad = _kupiec_pof_test(bad_exceed, alpha_tail=0.01)
    assert rate_bad == 0.04
    assert p_bad < 1e-6


def test_warehouse_garch_and_sarimax_invariants() -> None:
    cfg = load_config()
    with connect_warehouse(cfg, read_only=True) as wh:
        garch_p = wh.query_df("SELECT * FROM quant.garch_params")
        sar_bt = wh.query_df("SELECT * FROM quant.sarimax_backtest_metrics")

    assert (garch_p["persistence"] < 1.0).all()
    assert (garch_p["nu_dof"] > 2.0).all()
    assert (garch_p["aic_student_t"] < garch_p["aic_normal"]).all()

    for horizon in (30, 90):
        sub = sar_bt[sar_bt["horizon_days"] == horizon].groupby("model_name")["daily_rmse_usd"].mean()
        assert sub["SARIMAX"] < sub["Rolling_Mean_21D"]
        assert sub["SARIMAX"] < sub["Seasonal_Naive_5D"]
