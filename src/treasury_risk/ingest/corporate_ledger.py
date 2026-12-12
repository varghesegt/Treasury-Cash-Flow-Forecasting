from __future__ import annotations

from datetime import datetime, timezone
import numpy as np
import pandas as pd

from treasury_risk.config import PipelineConfig
from treasury_risk.ingest.market_feeds import build_aligned_market_panel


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


def build_counterparty_master() -> pd.DataFrame:
    return pd.DataFrame(
        COUNTERPARTIES,
        columns=[
            "counterparty_id",
            "counterparty_name",
            "country_iso3",
            "sector",
            "credit_rating",
            "default_currency",
            "payment_terms_days",
        ],
    )


def _business_day_flags(dates: pd.DatetimeIndex) -> pd.DataFrame:
    df = pd.DataFrame({"obs_date": dates})
    df["year_month"] = df["obs_date"].dt.to_period("M")
    df["rank_in_month"] = df.groupby("year_month").cumcount() + 1
    df["max_rank_in_month"] = df.groupby("year_month")["rank_in_month"].transform("max")
    df["is_month_end_bday"] = df["rank_in_month"] == df["max_rank_in_month"]
    df["is_collection_window"] = (df["rank_in_month"] >= df["max_rank_in_month"] - 2) | (
        df["rank_in_month"] <= 2
    )
    df["day"] = df["obs_date"].dt.day
    payroll_dates = set(df[df["day"] <= 26].groupby("year_month")["obs_date"].max())
    df["is_payroll_day"] = df["obs_date"].isin(payroll_dates)
    df["is_quarter_end_bday"] = df["is_month_end_bday"] & df["obs_date"].dt.month.isin([3, 6, 9, 12])
    df["dow"] = df["obs_date"].dt.day_of_week
    df["q4_season"] = df["obs_date"].dt.month.isin([10, 11]).astype(float)
    return df


def generate_corporate_cashflows(
    cfg: PipelineConfig,
    raw_market_df: pd.DataFrame,
    refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build counterparty master and a realistic multi-currency corporate AR/AP subledger."""
    cfg.raw_data_dir.mkdir(parents=True, exist_ok=True)
    cp_path = cfg.raw_data_dir / "counterparty_master.csv"
    ledger_parquet = cfg.raw_data_dir / "cashflow_ledger.parquet"
    ledger_csv = cfg.raw_data_dir / "cashflow_ledger.csv"

    counterparties = build_counterparty_master()
    if not refresh and cp_path.exists() and ledger_parquet.exists():
        cp_cached = pd.read_csv(cp_path)
        ledger_cached = pd.read_parquet(ledger_parquet)
        for col in ("posting_date", "due_date", "settlement_date"):
            ledger_cached[col] = pd.to_datetime(ledger_cached[col]).dt.normalize()
        return cp_cached, ledger_cached

    panel = build_aligned_market_panel(raw_market_df)
    panel["brent_lag10"] = panel["brent_oil"].shift(10).bfill()
    panel["dtb3_lag21"] = panel["us_3m_yield"].shift(21).bfill()
    panel["eur_lag5_ret"] = np.log(panel["eur_usd"] / panel["eur_usd"].shift(5)).fillna(0.0)

    ledger_start = pd.Timestamp(cfg.ledger_start_date)
    sub = panel[panel["obs_date"] >= ledger_start].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No market dates found on or after ledger_start_date={cfg.ledger_start_date}.")

    flags = _business_day_flags(pd.DatetimeIndex(sub["obs_date"]))
    rng = np.random.default_rng(cfg.seed)
    ingested_at = datetime.now(timezone.utc).replace(tzinfo=None)

    n_days = len(sub)
    wc_state = 0.0
    rows: list[dict[str, object]] = []
    txn_seq = 1

    def add_txn(
        settle_date: pd.Timestamp,
        terms: int,
        entity: str,
        cp_id: str,
        flow_type: str,
        category: str,
        currency: str,
        amount_ccy: float,
        is_floating: bool,
        delay_days: int = 0,
    ) -> None:
        nonlocal txn_seq
        amt = round(float(amount_ccy), 2)
        if amt <= 0:
            return
        due_dt = (settle_date - pd.Timedelta(days=delay_days)).normalize()
        post_dt = (due_dt - pd.Timedelta(days=terms)).normalize()
        rows.append(
            {
                "txn_id": f"TXN-{txn_seq:07d}",
                "posting_date": post_dt,
                "due_date": due_dt,
                "settlement_date": settle_date.normalize(),
                "entity_code": entity,
                "counterparty_id": cp_id,
                "flow_type": flow_type,
                "category": category,
                "currency": currency,
                "amount_ccy": amt,
                "payment_terms_days": int(terms),
                "is_floating_rate": bool(is_floating),
                "ingested_at": ingested_at,
            }
        )
        txn_seq += 1

    for i in range(n_days):
        dt = pd.Timestamp(sub.loc[i, "obs_date"])
        brent_l10 = float(sub.loc[i, "brent_lag10"])
        dtb3_l21 = float(sub.loc[i, "dtb3_lag21"])
        eur_ret5 = float(sub.loc[i, "eur_lag5_ret"])

        is_coll = bool(flags.loc[i, "is_collection_window"])
        is_month_end = bool(flags.loc[i, "is_month_end_bday"])
        is_qtr_end = bool(flags.loc[i, "is_quarter_end_bday"])
        is_payroll = bool(flags.loc[i, "is_payroll_day"])
        dow = int(flags.loc[i, "dow"])
        q4 = float(flags.loc[i, "q4_season"])

        # Persistent working-capital cycle (AR/AP clustering across business days).
        wc_state = 0.42 * wc_state + float(rng.normal(0.0, 1.0))
        coll_mult = 1.32 if is_coll else 0.92
        qtr_mult = 1.25 if is_qtr_end else 1.0
        dow_mult = {0: 0.94, 1: 1.03, 2: 1.04, 3: 1.02, 4: 0.97}.get(dow, 1.0)

        # 1. USD Export Customer Receivables (2 invoices/day)
        usd_ar_base = 112_000.0 * coll_mult * qtr_mult * dow_mult * (1.0 + 0.05 * wc_state + 0.06 * q4)
        for cp in ("CP_011", "CP_012"):
            amt = max(25_000.0, usd_ar_base * float(rng.lognormal(mean=0.0, sigma=0.22)))
            delay = int(rng.choice([0, 0, 0, 2, 5], p=[0.65, 0.15, 0.10, 0.06, 0.04]))
            add_txn(dt, 30, "DXB_HQ", cp, "RECEIVABLE", "CUSTOMER_INVOICE", "USD", amt, False, delay)

        # 2. EUR European Distributor Receivables (~80% of business days)
        if rng.random() < 0.82:
            eur_ar = 128_000.0 * coll_mult * (1.0 + 0.04 * wc_state - 0.35 * eur_ret5)
            eur_amt = max(20_000.0, eur_ar * float(rng.lognormal(mean=0.0, sigma=0.24)))
            cp_eur = "CP_004" if dow in (0, 2, 4) else "CP_006"
            terms_eur = 45 if cp_eur == "CP_004" else 60
            delay_eur = int(rng.choice([0, 0, 1, 4], p=[0.70, 0.15, 0.10, 0.05]))
            add_txn(dt, terms_eur, "EUR_OPS", cp_eur, "RECEIVABLE", "CUSTOMER_INVOICE", "EUR", eur_amt, False, delay_eur)

        # 3. AED Local UAE Receivables (daily B2B settlements)
        aed_ar = 335_000.0 * coll_mult * dow_mult * (1.0 + 0.03 * wc_state)
        aed_amt = max(80_000.0, aed_ar * float(rng.lognormal(mean=0.0, sigma=0.18)))
        cp_aed = "CP_001" if i % 2 == 0 else "CP_002"
        add_txn(dt, 30, "DXB_HQ", cp_aed, "RECEIVABLE", "CUSTOMER_INVOICE", "AED", aed_amt, False, 0)

        # 4. USD Domestic Raw Materials & Operating Supplier AP (daily)
        usd_ap = 188_000.0 * dow_mult * (1.0 + 0.08 * q4 - 0.03 * wc_state)
        usd_ap_amt = max(45_000.0, usd_ap * float(rng.lognormal(mean=0.0, sigma=0.20)))
        add_txn(dt, 30, "DXB_HQ", "CP_009", "PAYABLE", "SUPPLIER_AP", "USD", usd_ap_amt, False, 0)

        # 5. USD Energy & Maritime Freight Payables (Mon/Wed/Fri, explicitly linked to lagged Brent)
        if dow in (0, 2, 4):
            brent_excess = max(-20.0, brent_l10 - 70.0)
            freight_base = 64_000.0 + 1_850.0 * brent_excess
            freight_amt = max(28_000.0, freight_base * float(rng.lognormal(mean=0.0, sigma=0.16)))
            cp_frt = "CP_003" if dow in (0, 4) else "CP_010"
            add_txn(dt, 30, "DXB_LOG", cp_frt, "PAYABLE", "ENERGY_FREIGHT", "USD", freight_amt, False, 0)

        # 6. EUR Supplier AP (Tue/Thu/Fri — smaller than EUR AR so net EUR exposure is positive)
        if dow in (1, 3, 4):
            eur_ap = 74_000.0 * (1.0 + 0.07 * q4) * float(rng.lognormal(mean=0.0, sigma=0.18))
            add_txn(dt, 30, "EUR_OPS", "CP_005", "PAYABLE", "SUPPLIER_AP", "EUR", eur_ap, False, 0)

        # 7. GBP UK Specialist Vendor AP (Tue/Thu — creates structural short GBP exposure)
        if dow in (1, 3):
            gbp_ap = 46_000.0 * (1.0 + 0.06 * q4) * float(rng.lognormal(mean=0.0, sigma=0.19))
            cp_gbp = "CP_007" if dow == 1 else "CP_008"
            add_txn(dt, 45, "UK_DIST", cp_gbp, "PAYABLE", "SUPPLIER_AP", "GBP", gbp_ap, False, 0)

        # 8. Monthly AED Payroll Disbursement (around 26th of each month)
        if is_payroll:
            add_txn(dt, 0, "DXB_HQ", "CP_013", "PAYABLE", "PAYROLL", "AED", 1_180_000.0, False, 0)
            add_txn(dt, 0, "DXB_LOG", "CP_013", "PAYABLE", "PAYROLL", "AED", 470_000.0, False, 0)

        # 9. Monthly Floating-Rate Revolving Credit Facility Debt Service (month-end business day)
        if is_month_end:
            all_in_rate = max(0.015, (dtb3_l21 / 100.0) + (cfg.credit_spread_bps / 10000.0))
            monthly_interest = cfg.revolving_facility_usd * all_in_rate / 12.0
            add_txn(dt, 30, "DXB_HQ", "CP_014", "PAYABLE", "DEBT_SERVICE", "USD", monthly_interest, True, 0)
            if is_qtr_end:
                add_txn(dt, 90, "DXB_HQ", "CP_014", "PAYABLE", "DEBT_SERVICE", "USD", 175_000.0, True, 0)

    ledger = pd.DataFrame(rows)
    counterparties.to_csv(cp_path, index=False)
    ledger.to_parquet(ledger_parquet, index=False)
    ledger.to_csv(ledger_csv, index=False)
    return counterparties, ledger
