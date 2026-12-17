import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd

import config
import db
from src.forecasting import check_stationarity, fit_garch_models, run_sarimax_walk_forward
from src.ingest import generate_cashflows, get_market_data
from src.monte_carlo import run_monte_carlo


def get_dbt_bin():
    local = Path(sys.executable).parent / ("dbt.exe" if os.name == "nt" else "dbt")
    if local.exists():
        return str(local)
    return shutil.which("dbt") or "dbt"


def run_dbt(backend):
    env = os.environ.copy()
    env["DBT_SEND_ANONYMOUS_USAGE_STATS"] = "false"
    env["TREASURY_DUCKDB_PATH"] = str(config.DUCKDB_PATH)
    cmd = [
        get_dbt_bin(), "build",
        "--project-dir", str(config.DBT_DIR),
        "--profiles-dir", str(config.DBT_DIR),
        "--target", backend,
        "--no-version-check",
    ]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"dbt failed:\n{p.stdout}\n{p.stderr}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["duckdb", "postgres"], default=config.BACKEND)
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--skip-dbt", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print(f"Loading market feeds + cashflows (refresh={args.refresh_data})...")
    mkt = get_market_data(refresh=args.refresh_data)
    cps, ledger = generate_cashflows(mkt, refresh=args.refresh_data)

    db.save_table(mkt, "raw", "market_series_daily", backend=args.backend)
    db.save_table(cps, "raw", "counterparty_master", backend=args.backend)
    db.save_table(ledger, "raw", "cashflow_ledger", backend=args.backend)

    if not args.skip_dbt:
        print(f"Running dbt build ({args.backend})...")
        run_dbt(args.backend)

    treas = db.read_sql("SELECT * FROM marts.fct_treasury_daily ORDER BY full_date", backend=args.backend)
    mkt_marts = db.read_sql("SELECT * FROM marts.fct_market_daily ORDER BY full_date", backend=args.backend)

    print("Running stationarity checks + walk-forward SARIMAX...")
    diag = check_stationarity(treas, mkt_marts)
    sar = run_sarimax_walk_forward(treas)

    print("Fitting GARCH(1,1)-t models...")
    gar = fit_garch_models(mkt_marts)

    print(f"Simulating {config.N_PATHS} Monte Carlo paths...")
    mc = run_monte_carlo(treas, mkt_marts, sar, gar)

    sec = round(time.time() - t0, 1)
    audit = pd.DataFrame([{
        "run_timestamp_utc": datetime.now(timezone.utc).replace(tzinfo=None),
        "backend": args.backend,
        "market_raw_rows": len(mkt),
        "ledger_rows": len(ledger),
        "treasury_bdays": len(treas),
        "mc_paths": config.N_PATHS,
        "duration_sec": sec,
    }])

    db.save_table(diag, "quant", "series_diagnostics", backend=args.backend)
    db.save_table(sar["backtest_metrics"], "quant", "sarimax_backtest_metrics", backend=args.backend)
    db.save_table(sar["backtest_predictions"], "quant", "sarimax_backtest_predictions", backend=args.backend)
    db.save_table(sar["forward_forecast"], "quant", "sarimax_forward_forecast", backend=args.backend)
    db.save_table(pd.DataFrame([sar["summary"]]), "quant", "sarimax_model_summary", backend=args.backend)
    db.save_table(gar["params_table"], "quant", "garch_params", backend=args.backend)
    db.save_table(gar["vol_series"], "quant", "garch_vol_series", backend=args.backend)
    db.save_table(gar["backtest"], "quant", "garch_backtest", backend=args.backend)
    db.save_table(mc["summary"], "quant", "mc_risk_summary", backend=args.backend)
    db.save_table(mc["paths"], "quant", "mc_path_outcomes", backend=args.backend)
    db.save_table(mc["fan"], "quant", "mc_sample_fan_paths", backend=args.backend)
    db.save_table(mc["correlation"], "quant", "mc_correlation_matrix", backend=args.backend)
    db.save_table(audit, "quant", "pipeline_run_audit", backend=args.backend)

    print(f"\nFinished in {sec}s\n")
    cols = ["horizon_days", "scenario_id", "expected_cf_usd", "var_95_shortfall_usd", "var_99_shortfall_usd", "cvar_99_shortfall_usd", "prob_net_deficit"]
    print(mc["summary"][cols].to_string(index=False))


if __name__ == "__main__":
    main()
