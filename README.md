# Corporate Treasury Cash-Flow Forecasting & Monte Carlo Risk Pipeline

End-to-end analytics engineering and quantitative treasury risk pipeline combining public FX/commodity/Treasury market feeds (`yfinance` + FRED) with a multi-currency corporate AR/AP subledger (`USD`, `AED`, `EUR`, `GBP`) modeled in a Kimball Star Schema via `dbt Core`, forecasted with walk-forward `SARIMAX` and Student-*t* `GARCH(1,1)`, and stress-tested via a 10,000-path correlated Monte Carlo VaR/CVaR engine.

## Architecture

1. **Market & Subledger Ingestion (`src/treasury_risk/ingest/`)**
   - **Yahoo Finance (`yfinance`)**: `AED=X` (USD/AED), `EURUSD=X`, `GBPUSD=X`, `BZ=F` (Brent Crude), `CL=F` (WTI Crude), `GC=F` (Gold), plus `^TNX` / `^IRX` yield fallbacks.
   - **FRED CSV Feeds**: `DGS10` (10Y Treasury), `DTB3` (3M T-Bill), `T10YIE` (10Y Breakeven Inflation).
   - **Multi-Currency Corporate Subledger**: Daily B2B receivables and payables across UAE, EU, UK, and US counterparties featuring month-end/quarter-end collection clustering, monthly `AED` payroll cycles, 10-day lagged Brent crude energy/freight pass-through, and a floating-rate `SOFR/3M + 225 bps` revolving credit facility.

2. **dbt Core Kimball Star Schema (`dbt/`)**
   - **Staging Views (`staging`)**: Deduplication, signed cash-flow convention, and settlement lag calculation.
   - **Intermediate Views (`intermediate`)**: Continuous calendar spine, causal LOCF market panel (no future backfill leakage), and exact settlement-date FX translation respecting `PER_USD` (`USD/AED`) vs `USD_PER_CCY` (`EUR/USD`, `GBP/USD`) quote conventions.
   - **Star Schema Marts (`marts`)**:
     - Dimensions: `dim_date`, `dim_currency`, `dim_counterparty`, `dim_scenario`
     - Facts: `fct_cashflow_transactions`, `fct_market_daily`, `fct_treasury_daily_summary`
   - **Automated Data Quality**: 71 `dbt` tests covering `not_null`, `unique`, `accepted_values`, foreign-key `relationships`, plus custom singular accounting reconciliation and FX bound checks (`assert_daily_reconciliation`, `assert_cashflow_sign_convention`, `assert_fx_rates_positive`).
   - Compatible with both **DuckDB** (`--backend duckdb`, zero-config default) and **PostgreSQL 16** (`--backend postgres` via `docker-compose.yml`).

3. **Econometrics & Walk-Forward Validation (`src/treasury_risk/models/`)**
   - **Diagnostics (`diagnostics.py`)**: ADF, KPSS, Ljung-Box, and Engle ARCH-LM tests verifying level non-stationarity vs return stationarity and volatility clustering.
   - **Cash-Flow Forecasting (`cashflow_sarimax.py`)**: Expanding-window walk-forward validation across 30- and 90-business-day horizons using strictly causal calendar and origin-bounded lagged macro regressors (`brent_lag10`, `dtb3_lag21`), benchmarked against `Ridge_Macro`, `Seasonal_Naive_5D`, and `Rolling_Mean_21D`.
   - **Volatility Modeling (`volatility_garch.py`)**: Student-*t* `GARCH(1,1)` calibrated on `eur_usd`, `gbp_usd`, `brent_oil`, and `gold_usd`, evaluated out-of-sample with QLIKE loss and Kupiec POF 95%/99% VaR coverage tests against EWMA ($\lambda = 0.94$).

4. **10,000-Path Correlated Monte Carlo Engine (`src/treasury_risk/simulation/`)**
   - Cholesky-coupled `GARCH(1,1)` Student-*t* marginal copula for FX/commodities + calibrated Vasicek mean-reverting short rates + `USD/AED` peg/de-peg dynamics with antithetic variates (`10,000` paths per scenario/horizon) and bootstrap 95% CIs on 99% VaR and Expected Shortfall (CVaR).
   - Stress scenarios: `BASE_CASE`, `RATE_SHOCK_200BPS`, `OIL_SHOCK_40PCT`, `STAGFLATION_JOINT`, and `GCC_FX_TAIL`.

5. **Executive Treasury Dashboard (`dashboard/app.py`)**
   - Interactive Streamlit + Plotly cockpit supporting `30D`/`90D` horizons, `USD`/`AED` reporting currency toggle, stress attribution, walk-forward fold explorer, Monte Carlo tail histograms, GARCH volatility comparison, and warehouse lineage audit.

## Quickstart

### 1. Environment Setup (DuckDB Default)

```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\uv.exe pip install --python .\.venv\Scripts\python.exe -e .
```

### 2. Run End-to-End Pipeline

```powershell
# Refresh live Yahoo Finance + FRED data, rebuild dbt star schema, run SARIMAX/GARCH + 10k-path MC
.\.venv\Scripts\python.exe run_pipeline.py --refresh-data

# Re-run using cached raw snapshots
.\.venv\Scripts\python.exe run_pipeline.py
```

### 3. Launch Executive Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run dashboard\app.py
```

### 4. Run Automated Tests

```powershell
# dbt schema, FK, and reconciliation tests
.\.venv\Scripts\dbt.exe test --project-dir dbt --profiles-dir dbt --no-version-check

# Python econometrics, zero-leakage, Monte Carlo, and warehouse integration tests
.\.venv\Scripts\pytest.exe -v
```

### Optional PostgreSQL Backend

```powershell
docker compose up -d
.\.venv\Scripts\python.exe run_pipeline.py --backend postgres
```
