import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
DBT_DIR = BASE_DIR / "dbt"
DUCKDB_PATH = BASE_DIR / "data" / "warehouse" / "treasury.duckdb"

SEED = 42
BACKEND = os.environ.get("TREASURY_BACKEND", "duckdb")  # duckdb by default, can switch to postgres

START_DATE = "2020-01-01"
LEDGER_START = "2021-01-04"

# yahoo finance symbols
YF_TICKERS = {
    "USD_AED": {"ticker": "AED=X", "asset_class": "FX", "quote_ccy": "AED"},
    "EUR_USD": {"ticker": "EURUSD=X", "asset_class": "FX", "quote_ccy": "USD"},
    "GBP_USD": {"ticker": "GBPUSD=X", "asset_class": "FX", "quote_ccy": "USD"},
    "BRENT_OIL": {"ticker": "BZ=F", "asset_class": "COMMODITY", "quote_ccy": "USD"},
    "WTI_OIL": {"ticker": "CL=F", "asset_class": "COMMODITY", "quote_ccy": "USD"},
    "GOLD": {"ticker": "GC=F", "asset_class": "COMMODITY", "quote_ccy": "USD"},
    "US_10Y_YF": {"ticker": "^TNX", "asset_class": "RATES", "quote_ccy": "PCT"},
    "US_3M_YF": {"ticker": "^IRX", "asset_class": "RATES", "quote_ccy": "PCT"},
}

# fred macro / yield series (backup to yahoo yields since FRED is cleaner)
FRED_SERIES = {
    "US_10Y_FRED": {"series_id": "DGS10", "asset_class": "RATES", "quote_ccy": "PCT"},
    "US_3M_FRED": {"series_id": "DTB3", "asset_class": "RATES", "quote_ccy": "PCT"},
    "US_10Y_BREAKEVEN": {"series_id": "T10YIE", "asset_class": "MACRO", "quote_ccy": "PCT"},
}

# corporate credit line params
RCF_LIMIT_USD = 35_000_000.0
CREDIT_SPREAD_BPS = 225.0

# time series settings
HORIZONS = [30, 90]
MIN_TRAIN_DAYS = 650
WF_STEP = 63
SARIMAX_ORDER = (1, 0, 1)
# tried (1,0,1,5) first but lbfgs kept hitting convergence issues, (1,0,0,5) converges clean
SARIMAX_SEASONAL = (1, 0, 0, 5)
GARCH_FACTORS = ["eur_usd", "gbp_usd", "brent_oil", "gold_usd"]

# monte carlo stress scenarios
N_PATHS = 10000
SCENARIOS = [
    {
        "scenario_id": "BASE_CASE",
        "scenario_name": "Base Case",
        "rate_shock_bps": 0.0,
        "oil_shock_pct": 0.0,
        "fx_shock_pct": 0.0,
        "aed_depeg_pct": 0.0,
        "vol_mult": 1.0,
        "corr_stress": 0.0,
    },
    {
        "scenario_id": "RATE_SHOCK_200BPS",
        "scenario_name": "Rate Shock (+200 bps)",
        "rate_shock_bps": 200.0,
        "oil_shock_pct": 0.0,
        "fx_shock_pct": -0.025,
        "aed_depeg_pct": 0.0,
        "vol_mult": 1.25,
        "corr_stress": 0.15,
    },
    {
        "scenario_id": "OIL_SHOCK_40PCT",
        "scenario_name": "Oil Supply Shock (+40%)",
        "rate_shock_bps": 25.0,
        "oil_shock_pct": 0.40,
        "fx_shock_pct": -0.02,
        "aed_depeg_pct": 0.0,
        "vol_mult": 1.45,
        "corr_stress": 0.20,
    },
    {
        "scenario_id": "STAGFLATION_JOINT",
        "scenario_name": "Stagflation (+200 bps & +40% Oil)",
        "rate_shock_bps": 200.0,
        "oil_shock_pct": 0.40,
        "fx_shock_pct": -0.05,
        "aed_depeg_pct": 0.0,
        "vol_mult": 1.60,
        "corr_stress": 0.35,
    },
    {
        "scenario_id": "GCC_FX_TAIL",
        "scenario_name": "FX & Peg Tail Stress",
        "rate_shock_bps": 100.0,
        "oil_shock_pct": 0.0,
        "fx_shock_pct": -0.08,
        "aed_depeg_pct": 0.025,
        "vol_mult": 1.75,
        "corr_stress": 0.40,
    },
]
