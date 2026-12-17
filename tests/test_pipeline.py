import numpy as np
import pandas as pd
import pytest

import db
from src.forecasting import kupiec_test, make_calendar_features, make_lagged_exog
from src.ingest import generate_cashflows, get_market_data, validate_market_data
from src.monte_carlo import fix_psd_correlation


def test_market_validation_rules():
    bad_fx = pd.DataFrame([{
        "series_id": "EUR_USD", "asset_class": "FX",
        "obs_date": pd.Timestamp("2025-01-02"), "close_value": -1.05,
        "ingested_at": pd.Timestamp("2025-01-03"),
    }])
    with pytest.raises(ValueError):
        validate_market_data(bad_fx)

    # april 2020 WTI negative settle shouldn't blow up validation
    wti_2020 = pd.DataFrame([{
        "series_id": "WTI_OIL", "asset_class": "COMMODITY",
        "obs_date": pd.Timestamp("2020-04-20"), "close_value": -37.63,
        "ingested_at": pd.Timestamp("2025-01-03"),
    }])
    assert len(validate_market_data(wti_2020)) == 1


def test_cached_data_and_ledger():
    mkt = get_market_data(refresh=False)
    cps, ledger = generate_cashflows(mkt, refresh=False)
    assert not mkt.empty
    assert mkt.duplicated(subset=["series_id", "obs_date"]).sum() == 0
    assert len(cps) == 14
    assert (ledger["amount_ccy"] > 0).all()
    assert not ledger["settlement_date"].dt.day_of_week.isin([5, 6]).any()


def test_walk_forward_no_leakage():
    dates = pd.bdate_range("2024-01-01", periods=120)
    cal = make_calendar_features(dates)
    rng = np.random.default_rng(7)
    brent = 75.0 + np.cumsum(rng.normal(0, 1.0, 120))
    dtb3 = 4.5 + np.cumsum(rng.normal(0, 0.02, 120))

    origin = 70
    tr_a, te_a = make_lagged_exog(brent, dtb3, cal, origin, 30)

    brent_bad = brent.copy()
    dtb3_bad = dtb3.copy()
    brent_bad[origin + 1 :] = 9999.0
    dtb3_bad[origin + 1 :] = 99.0
    tr_b, te_b = make_lagged_exog(brent_bad, dtb3_bad, cal, origin, 30)

    pd.testing.assert_frame_equal(tr_a, tr_b)
    pd.testing.assert_frame_equal(te_a, te_b)


def test_kupiec_and_psd():
    ok = np.zeros(1000, dtype=bool)
    ok[:10] = True
    rate, pval = kupiec_test(ok, 0.01)
    assert rate == 0.01 and pval > 0.90

    indef = np.array([[1.0, 0.95, 0.95], [0.95, 1.0, -0.85], [0.95, -0.85, 1.0]])
    psd = fix_psd_correlation(indef)
    assert np.min(np.linalg.eigvalsh(psd)) > 0.0


def test_warehouse_and_risk_sanity():
    recon = db.read_sql("""
        SELECT
            (SELECT sum(signed_amount_usd) FROM marts.fct_cashflows) AS tx_sum,
            (SELECT sum(net_cashflow_usd) FROM marts.fct_treasury_daily) AS daily_sum
    """)
    assert abs(float(recon["tx_sum"].iloc[0]) - float(recon["daily_sum"].iloc[0])) < 0.01

    mc = db.read_sql("SELECT * FROM quant.mc_risk_summary")
    assert len(mc) == 10
    assert (mc["var_99_shortfall_usd"] >= mc["var_95_shortfall_usd"]).all()
    assert (mc["cvar_99_shortfall_usd"] >= mc["var_99_shortfall_usd"]).all()

    sar = db.read_sql("SELECT horizon_days, model_name, avg(daily_rmse_usd) AS rmse FROM quant.sarimax_backtest_metrics GROUP BY 1, 2")
    for h in (30, 90):
        sub = sar[sar["horizon_days"] == h].set_index("model_name")["rmse"]
        assert sub["SARIMAX"] < sub["Rolling_Mean_21D"]
