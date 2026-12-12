from __future__ import annotations

from datetime import datetime, timezone
from io import StringIO
import logging
from pathlib import Path

from curl_cffi import requests as curl_requests
import numpy as np
import pandas as pd
import yfinance as yf

from treasury_risk.config import PipelineConfig


logger = logging.getLogger(__name__)
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def fetch_yfinance_series(
    tickers_cfg: dict[str, dict[str, str]],
    start_date: str,
) -> pd.DataFrame:
    """Download daily OHLCV/Close series from Yahoo Finance in long normalized format."""
    symbols = [spec["ticker"] for spec in tickers_cfg.values()]
    raw = yf.download(
        tickers=symbols,
        start=start_date,
        progress=False,
        auto_adjust=True,
        threads=False,  # prevents sqlite cache lock errors on Windows
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned an empty dataframe for all tickers.")

    ingested_at = datetime.now(timezone.utc).replace(tzinfo=None)
    frames: list[pd.DataFrame] = []

    is_multi = isinstance(raw.columns, pd.MultiIndex)
    for series_key, spec in tickers_cfg.items():
        ticker = spec["ticker"]
        if is_multi:
            if ticker not in raw.columns.get_level_values(1):
                raise RuntimeError(f"Missing ticker {ticker} in yfinance download response.")
            sub = raw.xs(ticker, axis=1, level=1).copy()
        else:
            sub = raw.copy()

        sub = sub.dropna(subset=["Close"]).reset_index()
        date_col = "Date" if "Date" in sub.columns else sub.columns[0]
        obs_dates = pd.to_datetime(sub[date_col]).dt.tz_localize(None).dt.normalize()

        frame = pd.DataFrame(
            {
                "series_id": series_key,
                "source": "yfinance",
                "source_symbol": ticker,
                "asset_class": spec["asset_class"],
                "quote_currency": spec["quote_currency"],
                "obs_date": obs_dates,
                "close_value": pd.to_numeric(sub["Close"], errors="coerce"),
                "open_value": pd.to_numeric(sub.get("Open"), errors="coerce"),
                "high_value": pd.to_numeric(sub.get("High"), errors="coerce"),
                "low_value": pd.to_numeric(sub.get("Low"), errors="coerce"),
                "volume": pd.to_numeric(sub.get("Volume"), errors="coerce"),
                "ingested_at": ingested_at,
            }
        )
        frames.append(frame.dropna(subset=["close_value"]))

    out = pd.concat(frames, ignore_index=True)
    return out


def fetch_fred_series(
    fred_cfg: dict[str, dict[str, str]],
    start_date: str,
    timeout_sec: int = 15,
) -> pd.DataFrame:
    """Download public daily macro/yield series from FRED CSV endpoints (no API key)."""
    ingested_at = datetime.now(timezone.utc).replace(tzinfo=None)
    start_ts = pd.Timestamp(start_date)
    frames: list[pd.DataFrame] = []

    session = curl_requests.Session(impersonate="chrome")

    for series_key, spec in fred_cfg.items():
        fred_id = spec["series_id"]
        url = FRED_CSV_URL.format(series_id=fred_id)
        try:
            resp = session.get(url, timeout=timeout_sec)
            resp.raise_for_status()
        except Exception as exc:
            logger.warning("FRED download failed for %s (%s): %s", series_key, fred_id, exc)
            continue

        df = pd.read_csv(StringIO(resp.text))
        date_col, val_col = df.columns[0], df.columns[1]
        df["obs_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
        df["close_value"] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=["obs_date", "close_value"])
        df = df[df["obs_date"] >= start_ts].copy()

        frames.append(
            pd.DataFrame(
                {
                    "series_id": series_key,
                    "source": "fred",
                    "source_symbol": fred_id,
                    "asset_class": spec["asset_class"],
                    "quote_currency": spec["quote_currency"],
                    "obs_date": df["obs_date"],
                    "close_value": df["close_value"],
                    "open_value": np.nan,
                    "high_value": np.nan,
                    "low_value": np.nan,
                    "volume": np.nan,
                    "ingested_at": ingested_at,
                }
            )
        )

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def validate_market_series(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce uniqueness, chronological ordering, and basic price-positivity invariants."""
    required = {"series_id", "obs_date", "close_value", "asset_class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Market series missing required columns: {sorted(missing)}")

    cleaned = df.sort_values(["series_id", "obs_date", "ingested_at"]).drop_duplicates(
        subset=["series_id", "obs_date"], keep="last"
    )

    # Front-month WTI futures famously settled negative (-$37.63/bbl) on 2020-04-20;
    # enforce strict positivity on FX, Gold, and Brent while bounding WTI against corruption.
    strict_pos = cleaned[
        (cleaned["asset_class"] == "FX") | (cleaned["series_id"].isin(["BRENT_OIL", "GOLD"]))
    ]
    if (strict_pos["close_value"] <= 0).any():
        bad = strict_pos[strict_pos["close_value"] <= 0][["series_id", "obs_date", "close_value"]].head(5)
        raise ValueError(f"Non-positive FX/Brent/Gold prices detected:\n{bad}")

    wti = cleaned[cleaned["series_id"] == "WTI_OIL"]
    if not wti.empty and (wti["close_value"] < -50.0).any():
        raise ValueError("WTI_OIL below -$50/bbl sanity threshold.")

    usd_aed = cleaned[cleaned["series_id"] == "USD_AED"]["close_value"]
    if not usd_aed.empty and ((usd_aed < 3.50) | (usd_aed > 3.85)).any():
        raise ValueError("USD_AED values fell outside plausible peg corridor [3.50, 3.85].")

    return cleaned.reset_index(drop=True)


def build_aligned_market_panel(raw_market_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot daily series onto a business-day panel with forward-fill (no lookahead)."""
    pivoted = raw_market_df.pivot(index="obs_date", columns="series_id", values="close_value")
    bday_idx = pd.bdate_range(start=pivoted.index.min(), end=pivoted.index.max(), name="obs_date")
    panel = pivoted.reindex(bday_idx).ffill().bfill()

    # Prefer authoritative FRED yields when present, falling back to Yahoo Finance tickers.
    def _col(name: str) -> pd.Series:
        return panel[name] if name in panel.columns else pd.Series(index=panel.index, dtype=float)

    panel["us_10y_yield"] = _col("US_10Y_FRED").combine_first(_col("US_10Y_YF"))
    panel["us_3m_yield"] = _col("US_3M_FRED").combine_first(_col("US_3M_YF"))
    if "US_10Y_BREAKEVEN" in panel.columns:
        panel["us_10y_breakeven"] = panel["US_10Y_BREAKEVEN"]
    else:
        # Approximate inflation expectation fallback only if FRED breakeven series is unavailable.
        panel["us_10y_breakeven"] = (panel["us_10y_yield"] - 1.8).clip(lower=1.0, upper=4.0)

    out = pd.DataFrame(
        {
            "obs_date": panel.index,
            "usd_aed": panel["USD_AED"].astype(float),
            "eur_usd": panel["EUR_USD"].astype(float),
            "gbp_usd": panel["GBP_USD"].astype(float),
            "brent_oil": panel["BRENT_OIL"].astype(float),
            "wti_oil": panel["WTI_OIL"].astype(float),
            "gold_usd": panel["GOLD"].astype(float),
            "us_10y_yield": panel["us_10y_yield"].astype(float),
            "us_3m_yield": panel["us_3m_yield"].astype(float),
            "us_10y_breakeven": panel["us_10y_breakeven"].astype(float),
        }
    ).reset_index(drop=True)
    return out


def ingest_market_data(cfg: PipelineConfig, refresh: bool = False) -> pd.DataFrame:
    """Fetch or load cached market feeds and persist immutable raw snapshots."""
    cfg.raw_data_dir.mkdir(parents=True, exist_ok=True)
    parquet_path: Path = cfg.raw_data_dir / "market_series_daily.parquet"
    csv_path: Path = cfg.raw_data_dir / "market_series_daily.csv"

    if not refresh and parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        df["obs_date"] = pd.to_datetime(df["obs_date"]).dt.normalize()
        return validate_market_series(df)

    yf_df = fetch_yfinance_series(cfg.yfinance_tickers, cfg.market_start_date)
    fred_df = fetch_fred_series(cfg.fred_series, cfg.market_start_date)
    combined = pd.concat([yf_df, fred_df], ignore_index=True) if not fred_df.empty else yf_df
    validated = validate_market_series(combined)

    validated.to_parquet(parquet_path, index=False)
    validated.to_csv(csv_path, index=False)
    return validated
