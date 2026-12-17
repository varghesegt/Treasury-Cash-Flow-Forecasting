# Quick script I used to sanity-check the warehouse data, ADF/KPSS stationarity,
# SARIMAX walk-forward RMSE, and GARCH(1,1) t vs normal AIC before putting them in the dashboard.

import db

print("--- Market & Cashflow Summary ---")
print(db.read_sql("""
    SELECT count(*) AS days, min(full_date) AS start_dt, max(full_date) AS end_dt,
           round(avg(net_cashflow_usd), 2) AS avg_daily_net_cf,
           round(stddev_samp(net_cashflow_usd), 2) AS std_daily_net_cf
    FROM marts.fct_treasury_daily
"""))

print("\n--- Stationarity Diagnostics ---")
print(db.read_sql("SELECT series_name, transform, round(adf_pvalue, 4) AS adf_p, round(kpss_pvalue, 4) AS kpss_p, verdict FROM quant.series_diagnostics"))

print("\n--- SARIMAX Walk-Forward Average RMSE ---")
print(db.read_sql("""
    SELECT horizon_days, model_name, round(avg(daily_rmse_usd), 2) AS avg_rmse_usd,
           round(avg(coverage_95) * 100, 1) AS cov_95_pct
    FROM quant.sarimax_backtest_metrics
    GROUP BY 1, 2
    ORDER BY 1, 3
"""))

print("\n--- GARCH(1,1) Student-t vs Normal ---")
print(db.read_sql("SELECT factor, round(persistence, 4) AS pers, round(nu_dof, 2) AS nu, round(aic_t, 1) AS aic_t, round(aic_normal, 1) AS aic_norm FROM quant.garch_params"))
