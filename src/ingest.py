from datetime import datetime, timezone
from io import StringIO

from curl_cffi import requests as curl_requests
import numpy as np
import pandas as pd
import yfinance as yf

import config


# hardcoded mock counterparties across UAE, Europe, UK, US so the subledger feels realistic
COUNTERPARTIES = [
    ("CP_001", "Al-Futtaim Industrial Logistics LLC", "ARE", "Logistics", "A-", "AED", 30),
    ("CP_002", "Emirates Polymer Distribution", "ARE", "Petrochemicals", "BBB+", "AED", 45),
    ("CP_003", "Jebel Ali Marine Bunkering", "ARE", "Energy", "BBB", "USD", 30),
    ("CP_004", "RheinWerk Maschinenbau GmbH", "DEU", "Industrial", "A", "EUR", 45),
    ("CP_005", "NordHafen Components B.V.", "NLD", "Manufacturing", "A-", "EUR", 30),
    ("CP_006", "Iberia Flow Systems S.A.", "ESP", "Distribution", "BBB", "EUR", 60),
    ("CP_007", "Thames Precision Engineering Ltd", "GBR", "Components", "BBB+", "GBP", 45),
    ("CP_008", "Clyde Marine Equipment PLC", "GBR", "Maritime", "BBB", "GBP", 30),
    ("CP_009", "Gulf Coast Refining Supply Inc", "USA", "Energy", "A", "USD", 30),
    ("CP_010", "Pacific Rim Freight Forwarders", "SGP", "Shipping", "BBB+", "USD", 30),
    ("CP_011", "Atlantic Export Partners Corp", "USA", "Wholesale", "A-", "USD", 45),
    ("CP_012", "MidEast Precision Metals FZCO", "ARE", "Metals", "BBB+", "USD", 30),
    ("CP_013", "UAE Corporate Payroll Pool", "ARE", "Internal", "AAA", "AED", 0),
    ("CP_014", "MENA Syndicated RCF Facility", "ARE", "Banking", "AA-", "USD", 0),
]


def fetch_yfinance():
    tickers = [v["ticker"] for v in config.YF_TICKERS.values()]
    # note: threads=False avoids weird yfinance sqlite cache lock error on windows
    raw = yf.download(tickers, start=config.START_DATE, progress=False, auto_adjust=True, threads=False)
    if raw.empty:
        raise RuntimeError("yfinance returned empty dataframe")

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    dfs = []
    has_multi = isinstance(raw.columns, pd.MultiIndex)

    for name, info in config.YF_TICKERS.items():
        sym = info["ticker"]
        sub = raw.xs(sym, axis=1, level=1).copy() if has_multi else raw.copy()
        sub = sub.dropna(subset=["Close"]).reset_index()
        dt_col = "Date" if "Date" in sub.columns else sub.columns[0]
        dt_clean = pd.to_datetime(sub[dt_col]).dt.tz_localize(None).dt.normalize()

        part = pd.DataFrame({
            "series_id": name,
            "source": "yfinance",
            "source_symbol": sym,
            "asset_class": info["asset_class"],
            "quote_currency": info["quote_ccy"],
            "obs_date": dt_clean,
            "close_value": pd.to_numeric(sub["Close"], errors="coerce"),
            "open_value": pd.to_numeric(sub.get("Open"), errors="coerce"),
            "high_value": pd.to_numeric(sub.get("High"), errors="coerce"),
            "low_value": pd.to_numeric(sub.get("Low"), errors="coerce"),
            "volume": pd.to_numeric(sub.get("Volume"), errors="coerce"),
            "ingested_at": now,
        })
        dfs.append(part.dropna(subset=["close_value"]))

    return pd.concat(dfs, ignore_index=True)


def fetch_fred():
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    start_dt = pd.Timestamp(config.START_DATE)
    # regular requests timed out on fredgraph.csv sometimes, curl_cffi works reliably
    sess = curl_requests.Session(impersonate="chrome")
    dfs = []

    for name, info in config.FRED_SERIES.items():
        fid = info["series_id"]
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fid}"
        try:
            r = sess.get(url, timeout=15)
            r.raise_for_status()
        except Exception as e:
            print(f"warning: skipping FRED {fid} ({e})")
            continue

        tmp = pd.read_csv(StringIO(r.text))
        tmp["obs_date"] = pd.to_datetime(tmp.iloc[:, 0], errors="coerce").dt.normalize()
        tmp["close_value"] = pd.to_numeric(tmp.iloc[:, 1], errors="coerce")
        tmp = tmp.dropna(subset=["obs_date", "close_value"])
        tmp = tmp[tmp["obs_date"] >= start_dt]

        dfs.append(pd.DataFrame({
            "series_id": name,
            "source": "fred",
            "source_symbol": fid,
            "asset_class": info["asset_class"],
            "quote_currency": info["quote_ccy"],
            "obs_date": tmp["obs_date"],
            "close_value": tmp["close_value"],
            "open_value": np.nan,
            "high_value": np.nan,
            "low_value": np.nan,
            "volume": np.nan,
            "ingested_at": now,
        }))

    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def validate_market_data(df):
    df = df.sort_values(["series_id", "obs_date", "ingested_at"]).drop_duplicates(["series_id", "obs_date"], keep="last")

    # WTI actually settled at -37.63 on 2020-04-20 so dont reject negative WTI!
    must_be_pos = (df["asset_class"] == "FX") | df["series_id"].isin(["BRENT_OIL", "GOLD"])
    bad = df[must_be_pos & (df["close_value"] <= 0)]
    if not bad.empty:
        raise ValueError(f"Non-positive FX/Brent/Gold rows:\n{bad.head()}")

    wti = df[df["series_id"] == "WTI_OIL"]
    if not wti.empty and (wti["close_value"] < -50).any():
        raise ValueError("WTI_OIL went below -50, looks corrupted")

    aed = df[df["series_id"] == "USD_AED"]["close_value"]
    if not aed.empty and ((aed < 3.50) | (aed > 3.85)).any():
        raise ValueError("USD_AED outside peg band")

    return df.reset_index(drop=True)


def build_daily_panel(mkt_df):
    wide = mkt_df.pivot(index="obs_date", columns="series_id", values="close_value")
    bdays = pd.bdate_range(wide.index.min(), wide.index.max(), name="obs_date")
    wide = wide.reindex(bdays).ffill().bfill()

    def get_col(c):
        return wide[c] if c in wide.columns else pd.Series(index=wide.index, dtype=float)

    y10 = get_col("US_10Y_FRED").combine_first(get_col("US_10Y_YF"))
    y3m = get_col("US_3M_FRED").combine_first(get_col("US_3M_YF"))
    bei = wide["US_10Y_BREAKEVEN"] if "US_10Y_BREAKEVEN" in wide.columns else (y10 - 1.8).clip(1.0, 4.0)

    return pd.DataFrame({
        "obs_date": wide.index,
        "usd_aed": wide["USD_AED"].astype(float),
        "eur_usd": wide["EUR_USD"].astype(float),
        "gbp_usd": wide["GBP_USD"].astype(float),
        "brent_oil": wide["BRENT_OIL"].astype(float),
        "wti_oil": wide["WTI_OIL"].astype(float),
        "gold_usd": wide["GOLD"].astype(float),
        "us_10y_yield": y10.astype(float),
        "us_3m_yield": y3m.astype(float),
        "us_10y_breakeven": bei.astype(float),
    }).reset_index(drop=True)


def get_market_data(refresh=False):
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = config.RAW_DIR / "market_series_daily.parquet"

    if not refresh and cache.exists():
        df = pd.read_parquet(cache)
        df["obs_date"] = pd.to_datetime(df["obs_date"]).dt.normalize()
        return validate_market_data(df)

    df_yf = fetch_yfinance()
    df_fred = fetch_fred()
    all_mkt = pd.concat([df_yf, df_fred], ignore_index=True) if not df_fred.empty else df_yf
    all_mkt = validate_market_data(all_mkt)
    all_mkt.to_parquet(cache, index=False)
    return all_mkt


def generate_cashflows(mkt_df, refresh=False):
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    cp_csv = config.RAW_DIR / "counterparty_master.csv"
    ledger_pq = config.RAW_DIR / "cashflow_ledger.parquet"

    cps = pd.DataFrame(COUNTERPARTIES, columns=[
        "counterparty_id", "counterparty_name", "country_iso3",
        "sector", "credit_rating", "default_currency", "payment_terms_days",
    ])

    if not refresh and cp_csv.exists() and ledger_pq.exists():
        cp_df = pd.read_csv(cp_csv)
        l_df = pd.read_parquet(ledger_pq)
        for c in ("posting_date", "due_date", "settlement_date"):
            l_df[c] = pd.to_datetime(l_df[c]).dt.normalize()
        return cp_df, l_df

    panel = build_daily_panel(mkt_df)
    panel["brent_lag10"] = panel["brent_oil"].shift(10).bfill()
    panel["dtb3_lag21"] = panel["us_3m_yield"].shift(21).bfill()
    panel["eur_lag5_ret"] = np.log(panel["eur_usd"] / panel["eur_usd"].shift(5)).fillna(0.0)

    sub = panel[panel["obs_date"] >= pd.Timestamp(config.LEDGER_START)].reset_index(drop=True)
    cal = pd.DataFrame({"obs_date": sub["obs_date"]})
    cal["ym"] = cal["obs_date"].dt.to_period("M")
    cal["rank_m"] = cal.groupby("ym").cumcount() + 1
    cal["max_m"] = cal.groupby("ym")["rank_m"].transform("max")
    payroll_days = set(cal[cal["obs_date"].dt.day <= 26].groupby("ym")["obs_date"].max())

    rng = np.random.default_rng(config.SEED)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    rows = []
    txn_num = 1
    wc = 0.0

    def push(dt, terms, entity, cp, ftype, cat, ccy, amt, floating=False, delay=0):
        nonlocal txn_num
        amt = round(float(amt), 2)
        if amt <= 0:
            return
        due = (dt - pd.Timedelta(days=delay)).normalize()
        post = (due - pd.Timedelta(days=terms)).normalize()
        rows.append({
            "txn_id": f"TXN-{txn_num:07d}",
            "posting_date": post,
            "due_date": due,
            "settlement_date": dt.normalize(),
            "entity_code": entity,
            "counterparty_id": cp,
            "flow_type": ftype,
            "category": cat,
            "currency": ccy,
            "amount_ccy": amt,
            "payment_terms_days": int(terms),
            "is_floating_rate": bool(floating),
            "ingested_at": now,
        })
        txn_num += 1

    for i in range(len(sub)):
        dt = pd.Timestamp(sub.loc[i, "obs_date"])
        brent_l10 = float(sub.loc[i, "brent_lag10"])
        dtb3_l21 = float(sub.loc[i, "dtb3_lag21"])
        eur_r5 = float(sub.loc[i, "eur_lag5_ret"])

        rk = int(cal.loc[i, "rank_m"])
        mx = int(cal.loc[i, "max_m"])
        is_me = rk == mx
        is_qe = is_me and dt.month in (3, 6, 9, 12)
        is_coll = (rk <= 2) or (rk >= mx - 2)
        dow = dt.day_of_week
        q4 = 1.0 if dt.month in (10, 11) else 0.0

        # working capital momentum
        wc = 0.42 * wc + float(rng.normal(0.0, 1.0))
        c_mult = 1.32 if is_coll else 0.92
        q_mult = 1.25 if is_qe else 1.0
        d_mult = {0: 0.94, 1: 1.03, 2: 1.04, 3: 1.02, 4: 0.97}.get(dow, 1.0)

        # USD export receivables
        usd_ar = 112000.0 * c_mult * q_mult * d_mult * (1.0 + 0.05 * wc + 0.06 * q4)
        for cp in ("CP_011", "CP_012"):
            amt = max(25000.0, usd_ar * float(rng.lognormal(0, 0.22)))
            delay = int(rng.choice([0, 0, 0, 2, 5], p=[0.65, 0.15, 0.10, 0.06, 0.04]))
            push(dt, 30, "DXB_HQ", cp, "RECEIVABLE", "CUSTOMER_INVOICE", "USD", amt, delay=delay)

        # EUR distributor receivables
        if rng.random() < 0.82:
            eur_ar = 128000.0 * c_mult * (1.0 + 0.04 * wc - 0.35 * eur_r5)
            amt = max(20000.0, eur_ar * float(rng.lognormal(0, 0.24)))
            cp_e = "CP_004" if dow in (0, 2, 4) else "CP_006"
            terms_e = 45 if cp_e == "CP_004" else 60
            delay_e = int(rng.choice([0, 0, 1, 4], p=[0.70, 0.15, 0.10, 0.05]))
            push(dt, terms_e, "EUR_OPS", cp_e, "RECEIVABLE", "CUSTOMER_INVOICE", "EUR", amt, delay=delay_e)

        # AED local sales
        aed_ar = 335000.0 * c_mult * d_mult * (1.0 + 0.03 * wc)
        push(dt, 30, "DXB_HQ", "CP_001" if i % 2 == 0 else "CP_002", "RECEIVABLE", "CUSTOMER_INVOICE", "AED", max(80000.0, aed_ar * float(rng.lognormal(0, 0.18))))

        # USD raw material suppliers
        usd_ap = 188000.0 * d_mult * (1.0 + 0.08 * q4 - 0.03 * wc)
        push(dt, 30, "DXB_HQ", "CP_009", "PAYABLE", "SUPPLIER_AP", "USD", max(45000.0, usd_ap * float(rng.lognormal(0, 0.20))))

        # USD shipping & energy bills on Mon/Wed/Fri (linked to lagged Brent)
        if dow in (0, 2, 4):
            freight = 64000.0 + 1850.0 * max(-20.0, brent_l10 - 70.0)
            push(dt, 30, "DXB_LOG", "CP_003" if dow in (0, 4) else "CP_010", "PAYABLE", "ENERGY_FREIGHT", "USD", max(28000.0, freight * float(rng.lognormal(0, 0.16))))

        # EUR & GBP payables
        if dow in (1, 3, 4):
            push(dt, 30, "EUR_OPS", "CP_005", "PAYABLE", "SUPPLIER_AP", "EUR", 74000.0 * (1.0 + 0.07 * q4) * float(rng.lognormal(0, 0.18)))

        if dow in (1, 3):
            push(dt, 45, "UK_DIST", "CP_007" if dow == 1 else "CP_008", "PAYABLE", "SUPPLIER_AP", "GBP", 46000.0 * (1.0 + 0.06 * q4) * float(rng.lognormal(0, 0.19)))

        # AED payroll around 26th of each month
        if dt in payroll_days:
            push(dt, 0, "DXB_HQ", "CP_013", "PAYABLE", "PAYROLL", "AED", 1180000.0)
            push(dt, 0, "DXB_LOG", "CP_013", "PAYABLE", "PAYROLL", "AED", 470000.0)

        # Month-end revolving facility interest (3M yield + 225 bps)
        if is_me:
            rate = max(0.015, (dtb3_l21 / 100.0) + (config.CREDIT_SPREAD_BPS / 10000.0))
            interest = config.RCF_LIMIT_USD * rate / 12.0
            push(dt, 30, "DXB_HQ", "CP_014", "PAYABLE", "DEBT_SERVICE", "USD", interest, floating=True)
            if is_qe:
                push(dt, 90, "DXB_HQ", "CP_014", "PAYABLE", "DEBT_SERVICE", "USD", 175000.0, floating=True)

    ledger = pd.DataFrame(rows)
    cps.to_csv(cp_csv, index=False)
    ledger.to_parquet(ledger_pq, index=False)
    return cps, ledger
