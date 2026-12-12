from __future__ import annotations

from treasury_risk.config import load_config
from treasury_risk.db import connect_warehouse


def test_star_schema_marts_populated_and_reconciled() -> None:
    cfg = load_config()
    required_tables = [
        "marts.dim_date",
        "marts.dim_currency",
        "marts.dim_counterparty",
        "marts.dim_scenario",
        "marts.fct_cashflow_transactions",
        "marts.fct_market_daily",
        "marts.fct_treasury_daily_summary",
        "quant.series_diagnostics",
        "quant.sarimax_backtest_metrics",
        "quant.sarimax_forward_forecast",
        "quant.garch_params",
        "quant.garch_backtest_summary",
        "quant.mc_risk_summary",
        "quant.mc_path_outcomes",
    ]
    with connect_warehouse(cfg, read_only=True) as wh:
        for tbl in required_tables:
            cnt = int(wh.query_df(f"SELECT count(*) AS n FROM {tbl}")["n"].iloc[0])
            assert cnt > 0, f"Expected non-empty table {tbl}"

        recon = wh.query_df(
            """
            SELECT
                (SELECT sum(signed_amount_usd) FROM marts.fct_cashflow_transactions) AS tx_total,
                (SELECT sum(net_cashflow_usd) FROM marts.fct_treasury_daily_summary) AS summary_total
            """
        )
        diff = abs(float(recon["tx_total"].iloc[0]) - float(recon["summary_total"].iloc[0]))
        assert diff < 0.01

        null_fks = int(
            wh.query_df(
                """
                SELECT count(*) AS n
                FROM marts.fct_cashflow_transactions
                WHERE date_key IS NULL OR currency_key IS NULL OR counterparty_key IS NULL
                """
            )["n"].iloc[0]
        )
        assert null_fks == 0
