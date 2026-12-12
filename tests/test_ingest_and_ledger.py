from __future__ import annotations

import pandas as pd
import pytest

from treasury_risk.config import load_config
from treasury_risk.ingest.corporate_ledger import generate_corporate_cashflows
from treasury_risk.ingest.market_feeds import ingest_market_data, validate_market_series


def test_validate_market_series_rejects_negative_fx() -> None:
    df = pd.DataFrame(
        [
            {
                "series_id": "EUR_USD",
                "asset_class": "FX",
                "obs_date": pd.Timestamp("2025-01-02"),
                "close_value": -1.08,
                "ingested_at": pd.Timestamp("2025-01-03"),
            }
        ]
    )
    with pytest.raises(ValueError, match="Non-positive"):
        validate_market_series(df)


def test_validate_market_series_allows_2020_negative_wti() -> None:
    df = pd.DataFrame(
        [
            {
                "series_id": "WTI_OIL",
                "asset_class": "COMMODITY",
                "obs_date": pd.Timestamp("2020-04-20"),
                "close_value": -37.63,
                "ingested_at": pd.Timestamp("2025-01-03"),
            },
            {
                "series_id": "USD_AED",
                "asset_class": "FX",
                "obs_date": pd.Timestamp("2020-04-20"),
                "close_value": 3.6725,
                "ingested_at": pd.Timestamp("2025-01-03"),
            },
        ]
    )
    out = validate_market_series(df)
    assert len(out) == 2


def test_validate_market_series_rejects_broken_peg() -> None:
    df = pd.DataFrame(
        [
            {
                "series_id": "USD_AED",
                "asset_class": "FX",
                "obs_date": pd.Timestamp("2025-01-02"),
                "close_value": 4.25,
                "ingested_at": pd.Timestamp("2025-01-03"),
            }
        ]
    )
    with pytest.raises(ValueError, match="plausible peg corridor"):
        validate_market_series(df)


def test_cached_market_and_ledger_invariants() -> None:
    cfg = load_config()
    mkt = ingest_market_data(cfg, refresh=False)
    cps, ledger = generate_corporate_cashflows(cfg, mkt, refresh=False)

    assert not mkt.empty
    assert {"USD_AED", "EUR_USD", "GBP_USD", "BRENT_OIL", "GOLD"}.issubset(set(mkt["series_id"]))
    assert mkt.duplicated(subset=["series_id", "obs_date"]).sum() == 0

    assert len(cps) >= 10
    assert (ledger["amount_ccy"] > 0).all()
    assert set(ledger["currency"]).issubset({"USD", "AED", "EUR", "GBP"})
    assert not ledger["settlement_date"].dt.day_of_week.isin([5, 6]).any()
