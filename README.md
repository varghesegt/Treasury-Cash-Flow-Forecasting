# Treasury Cash-Flow Forecasting & Monte Carlo Risk

Built this project for quantitative finance / treasury analytics practice (matching UoB Dubai's Time Series, Stochastic Processes, and Mathematical Finance topics alongside dbt data engineering).

Instead of doing everything inside one messy notebook, it pulls public FX/commodity/Treasury data from Yahoo Finance + FRED, combines it with simulated multi-currency corporate receivables and payables (`USD`, `AED`, `EUR`, `GBP`), builds a star schema in dbt, runs walk-forward SARIMAX + GARCH(1,1) models, and simulates 10,000 Monte Carlo paths to compute 95%/99% VaR and CVaR under rate and oil shock scenarios.

## Repo Layout

- `config.py` - tickers, FRED series, SARIMAX/GARCH settings, and stress scenario definitions
- `db.py` - simple helper for DuckDB (default) and PostgreSQL (`docker-compose.yml`)
- `src/ingest.py` - fetches `yfinance` + FRED data and generates the corporate AR/AP ledger
- `src/forecasting.py` - ADF/KPSS/ARCH checks, expanding-window walk-forward SARIMAX, and GARCH(1,1) Student-t models
- `src/monte_carlo.py` - 10,000-path correlated simulation for 30-day and 90-day VaR / Expected Shortfall (CVaR)
- `dbt/` - dbt project (`staging` views -> `marts` star schema with `dim_date`, `dim_currency`, `dim_counterparty`, `dim_scenario`, `fct_market_daily`, `fct_cashflows`, `fct_treasury_daily`) + data quality tests
- `app.py` - Streamlit + Plotly dashboard
- `explore.py` - quick script to inspect stationarity, RMSE, and GARCH AIC tables from DuckDB
- `tests/test_pipeline.py` - pytest checks (data validation, no future leakage in walk-forward features, VaR/CVaR sanity, accounting reconciliation)

## Notes & Things I Ran Into

- `yfinance` throws SQLite cache lock errors on Windows when downloading multiple tickers in parallel, so `threads=False` is set in `src/ingest.py`.
- `WTI_OIL` (`CL=F`) actually settled at `-$37.63` on 2020-04-20, so the price validator only enforces `> 0` on FX, Brent, and Gold instead of failing on historical WTI.
- Plain `requests` kept timing out on `fredgraph.csv`, so `curl_cffi` is used for FRED downloads.
- Tried `SARIMAX` with `seasonal_order=(1,0,1,5)` first and L-BFGS kept failing to converge; switching to `(1,0,0,5)` with `concentrate_scale=True` converged cleanly and runs much faster.
- Walk-forward CV is strictly expanding-window with lagged Brent (10d) and US 3M yield (21d) clamped to the forecast origin date so nothing leaks from the test window.

## Setup & Usage

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the pipeline (uses cached raw parquet in `data/raw/` by default, or pass `--refresh-data` to re-download Yahoo Finance + FRED):

```bash
python run_pipeline.py
python run_pipeline.py --refresh-data
```

Open the dashboard:

```bash
streamlit run app.py
```

Run tests:

```bash
dbt test --project-dir dbt --profiles-dir dbt
pytest -v
```

To run against PostgreSQL instead of DuckDB:

```bash
docker compose up -d
python run_pipeline.py --backend postgres
```
