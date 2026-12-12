from __future__ import annotations

import argparse
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pandas as pd

from treasury_risk.config import PipelineConfig, load_config
from treasury_risk.db import connect_warehouse
from treasury_risk.ingest.corporate_ledger import generate_corporate_cashflows
from treasury_risk.ingest.market_feeds import ingest_market_data
from treasury_risk.models.cashflow_sarimax import run_walk_forward_sarimax
from treasury_risk.models.diagnostics import run_series_diagnostics
from treasury_risk.models.volatility_garch import fit_and_validate_garch
from treasury_risk.simulation.monte_carlo import run_monte_carlo_suite


logger = logging.getLogger(__name__)


def _resolve_dbt_executable() -> str:
    py_dir = Path(sys.executable).parent
    candidate = py_dir / ("dbt.exe" if os.name == "nt" else "dbt")
    if candidate.exists():
        return str(candidate)
    found = shutil.which("dbt")
    if found:
        return found
    raise FileNotFoundError("Could not find dbt executable in active virtualenv or PATH.")


def run_dbt_build(cfg: PipelineConfig, backend: str) -> tuple[int, str]:
    dbt_bin = _resolve_dbt_executable()
    env = os.environ.copy()
    env["DBT_SEND_ANONYMOUS_USAGE_STATS"] = "false"
    env["TREASURY_DUCKDB_PATH"] = str(cfg.duckdb_path)

    cmd = [
        dbt_bin,
        "build",
        "--project-dir",
        str(cfg.dbt_dir),
        "--profiles-dir",
        str(cfg.dbt_dir),
        "--target",
        backend,
        "--no-version-check",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    combined_log = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if proc.returncode != 0:
        raise RuntimeError(f"dbt build failed (exit {proc.returncode}):\n{combined_log}")
    return proc.returncode, combined_log


def run_pipeline(
    cfg: PipelineConfig,
    backend: str | None = None,
    refresh_data: bool = False,
    skip_dbt: bool = False,
) -> dict[str, object]:
    """Execute full ingest -> dbt Star Schema -> SARIMAX/GARCH -> Monte Carlo pipeline."""
    t_start = time.perf_counter()
    resolved_backend = (backend or cfg.default_backend).lower()

    logger.info("Ingesting market series (refresh=%s) and corporate subledger...", refresh_data)
    market_raw = ingest_market_data(cfg, refresh=refresh_data)
    counterparties, ledger = generate_corporate_cashflows(cfg, market_raw, refresh=refresh_data)

    with connect_warehouse(cfg, backend=resolved_backend) as wh:
        wh.write_table(market_raw, "raw", "market_series_daily")
        wh.write_table(counterparties, "raw", "counterparty_master")
        wh.write_table(ledger, "raw", "cashflow_ledger")

    dbt_log = ""
    if not skip_dbt:
        logger.info("Running dbt build against target '%s'...", resolved_backend)
        _, dbt_log = run_dbt_build(cfg, resolved_backend)

    with connect_warehouse(cfg, backend=resolved_backend, read_only=(resolved_backend == "duckdb")) as wh:
        treasury_daily = wh.query_df("SELECT * FROM marts.fct_treasury_daily_summary ORDER BY full_date")
        market_daily = wh.query_df("SELECT * FROM marts.fct_market_daily ORDER BY full_date")

    logger.info("Running stationarity diagnostics, walk-forward SARIMAX, and GARCH(1,1)...")
    diag_df = run_series_diagnostics(treasury_daily, market_daily)
    sarimax_art = run_walk_forward_sarimax(treasury_daily, cfg)
    garch_art = fit_and_validate_garch(market_daily, cfg)

    logger.info("Running %d-path Monte Carlo VaR/CVaR stress suite...", cfg.mc_n_paths)
    mc_art = run_monte_carlo_suite(
        treasury_df=treasury_daily,
        market_df=market_daily,
        sarimax_artifacts=sarimax_art,
        garch_artifacts=garch_art,
        cfg=cfg,
    )

    elapsed = time.perf_counter() - t_start
    sarimax_summary_df = pd.DataFrame([sarimax_art.model_summary_stats])
    audit_df = pd.DataFrame(
        [
            {
                "run_timestamp_utc": datetime.now(timezone.utc).replace(tzinfo=None),
                "backend": resolved_backend,
                "market_raw_rows": int(len(market_raw)),
                "ledger_rows": int(len(ledger)),
                "treasury_bdays": int(len(treasury_daily)),
                "mc_paths_per_scenario": int(cfg.mc_n_paths),
                "duration_seconds": float(round(elapsed, 2)),
                "dbt_executed": bool(not skip_dbt),
            }
        ]
    )

    with connect_warehouse(cfg, backend=resolved_backend) as wh:
        wh.write_table(diag_df, "quant", "series_diagnostics")
        wh.write_table(sarimax_art.backtest_metrics, "quant", "sarimax_backtest_metrics")
        wh.write_table(sarimax_art.backtest_predictions, "quant", "sarimax_backtest_predictions")
        wh.write_table(sarimax_art.forward_forecast, "quant", "sarimax_forward_forecast")
        wh.write_table(sarimax_summary_df, "quant", "sarimax_model_summary")
        wh.write_table(garch_art.params_table, "quant", "garch_params")
        wh.write_table(garch_art.vol_series, "quant", "garch_vol_series")
        wh.write_table(garch_art.backtest_summary, "quant", "garch_backtest_summary")
        wh.write_table(mc_art.summary_metrics, "quant", "mc_risk_summary")
        wh.write_table(mc_art.path_outcomes, "quant", "mc_path_outcomes")
        wh.write_table(mc_art.sample_fan_paths, "quant", "mc_sample_fan_paths")
        wh.write_table(mc_art.correlation_matrix, "quant", "mc_correlation_matrix")
        wh.write_table(audit_df, "quant", "pipeline_run_audit")

    logger.info("Pipeline completed in %.1fs.", elapsed)
    return {
        "duration_seconds": elapsed,
        "mc_summary": mc_art.summary_metrics,
        "sarimax_summary": sarimax_art.model_summary_stats,
        "garch_backtest": garch_art.backtest_summary,
        "dbt_log_tail": "\n".join(dbt_log.splitlines()[-8:]) if dbt_log else "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run end-to-end Treasury Risk & Forecasting Pipeline.")
    parser.add_argument("--config", type=Path, default=None, help="Optional path to pipeline.yaml")
    parser.add_argument(
        "--backend",
        choices=["duckdb", "postgres"],
        default=None,
        help="Warehouse backend target (defaults to config setting)",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Fetch fresh market feeds from Yahoo Finance and FRED instead of using cached raw data.",
    )
    parser.add_argument(
        "--skip-dbt",
        action="store_true",
        help="Skip dbt build if marts are already materialized.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = load_config(args.config)
    result = run_pipeline(
        cfg=cfg,
        backend=args.backend,
        refresh_data=args.refresh_data,
        skip_dbt=args.skip_dbt,
    )
    print("\n=== Monte Carlo VaR / CVaR Summary ===")
    print(
        result["mc_summary"][
            [
                "horizon_days",
                "scenario_id",
                "expected_cf_usd",
                "var_95_shortfall_usd",
                "var_99_shortfall_usd",
                "cvar_95_shortfall_usd",
                "cvar_99_shortfall_usd",
                "prob_net_deficit",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
