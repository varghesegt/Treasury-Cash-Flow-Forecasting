from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from treasury_risk.config import load_config
from treasury_risk.db import connect_warehouse


st.set_page_config(
    page_title="Treasury Risk & Cash-Flow Cockpit",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1440px;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
    }
    h1, h2, h3 {
        color: #0f172a;
        letter-spacing: -0.015em;
    }
    .section-note {
        font-size: 0.85rem;
        color: #475569;
        margin-bottom: 0.65rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


PALETTE = {
    "navy": "#1e3a8a",
    "slate": "#334155",
    "teal": "#0f766e",
    "amber": "#b45309",
    "crimson": "#b91c1c",
    "muted": "#94a3b8",
    "band_outer": "rgba(30, 58, 138, 0.12)",
    "band_inner": "rgba(30, 58, 138, 0.24)",
    "tail_fill": "rgba(185, 28, 28, 0.20)",
}


def _fmt_ccy(val: float, ccy: str) -> str:
    sign = "-" if val < 0 else ""
    abs_v = abs(val)
    if abs_v >= 1e6:
        return f"{sign}{ccy} {abs_v / 1e6:,.2f}M"
    if abs_v >= 1e3:
        return f"{sign}{ccy} {abs_v / 1e3:,.1f}K"
    return f"{sign}{ccy} {abs_v:,.0f}"


@st.cache_data(ttl=120)
def load_warehouse_snapshot(backend: str) -> dict[str, pd.DataFrame]:
    cfg = load_config()
    queries = {
        "audit": "SELECT * FROM quant.pipeline_run_audit ORDER BY run_timestamp_utc DESC LIMIT 5",
        "treasury": "SELECT * FROM marts.fct_treasury_daily_summary ORDER BY full_date",
        "market": "SELECT * FROM marts.fct_market_daily ORDER BY full_date",
        "scenarios": "SELECT * FROM marts.dim_scenario ORDER BY scenario_id",
        "mc_summary": "SELECT * FROM quant.mc_risk_summary",
        "mc_paths": "SELECT * FROM quant.mc_path_outcomes",
        "mc_fan": "SELECT * FROM quant.mc_sample_fan_paths ORDER BY horizon_days, scenario_id, step_ahead",
        "mc_corr": "SELECT * FROM quant.mc_correlation_matrix",
        "sarimax_metrics": "SELECT * FROM quant.sarimax_backtest_metrics",
        "sarimax_preds": "SELECT * FROM quant.sarimax_backtest_predictions",
        "sarimax_fwd": "SELECT * FROM quant.sarimax_forward_forecast ORDER BY step_ahead",
        "sarimax_model": "SELECT * FROM quant.sarimax_model_summary",
        "garch_params": "SELECT * FROM quant.garch_params",
        "garch_vol": "SELECT * FROM quant.garch_vol_series ORDER BY factor, full_date",
        "garch_bt": "SELECT * FROM quant.garch_backtest_summary",
        "diagnostics": "SELECT * FROM quant.series_diagnostics",
        "ccy_breakdown": """
            SELECT
                currency_code,
                flow_type,
                category,
                count(*) AS txn_count,
                sum(signed_amount_ccy) AS net_amount_ccy,
                sum(signed_amount_usd) AS net_amount_usd
            FROM marts.fct_cashflow_transactions
            WHERE settlement_date >= (SELECT max(settlement_date) - interval '365 days' FROM marts.fct_cashflow_transactions)
            GROUP BY 1, 2, 3
            ORDER BY abs(sum(signed_amount_usd)) DESC
        """,
        "table_counts": """
            SELECT 'marts.dim_date' AS table_name, count(*) AS row_count FROM marts.dim_date
            UNION ALL SELECT 'marts.dim_currency', count(*) FROM marts.dim_currency
            UNION ALL SELECT 'marts.dim_counterparty', count(*) FROM marts.dim_counterparty
            UNION ALL SELECT 'marts.dim_scenario', count(*) FROM marts.dim_scenario
            UNION ALL SELECT 'marts.fct_cashflow_transactions', count(*) FROM marts.fct_cashflow_transactions
            UNION ALL SELECT 'marts.fct_market_daily', count(*) FROM marts.fct_market_daily
            UNION ALL SELECT 'marts.fct_treasury_daily_summary', count(*) FROM marts.fct_treasury_daily_summary
            UNION ALL SELECT 'quant.mc_path_outcomes', count(*) FROM quant.mc_path_outcomes
        """,
        "recent_txns": """
            SELECT
                f.settlement_date,
                f.txn_id,
                f.entity_code,
                cp.counterparty_name,
                cp.country_iso3,
                f.flow_type,
                f.category,
                f.currency_code,
                round(f.signed_amount_ccy, 2) AS signed_amount_ccy,
                round(f.fx_rate_to_usd, 4) AS fx_rate_to_usd,
                round(f.signed_amount_usd, 2) AS signed_amount_usd
            FROM marts.fct_cashflow_transactions f
            JOIN marts.dim_counterparty cp ON f.counterparty_key = cp.counterparty_key
            ORDER BY f.settlement_date DESC, f.txn_id DESC
            LIMIT 100
        """,
    }
    out: dict[str, pd.DataFrame] = {}
    with connect_warehouse(cfg, backend=backend, read_only=(backend == "duckdb")) as wh:
        for key, sql in queries.items():
            out[key] = wh.query_df(sql)
    return out


def _apply_plotly_style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=42, b=16),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#1e293b"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5e1")
    fig.update_yaxes(gridcolor="#f1f5f9", zerolinecolor="#cbd5e1")
    return fig


def main() -> None:
    cfg = load_config()
    backend = os.environ.get("TREASURY_BACKEND", cfg.default_backend)

    try:
        data = load_warehouse_snapshot(backend)
    except Exception as exc:
        st.error(
            f"Unable to query warehouse backend '{backend}'. "
            f"Run `python run_pipeline.py` first to materialize dbt marts and quant tables.\n\nDetails: {exc}"
        )
        st.stop()

    treasury = data["treasury"]
    market = data["market"]
    mc_sum = data["mc_summary"]
    mc_paths = data["mc_paths"]
    mc_fan = data["mc_fan"]
    audit = data["audit"].iloc[0]

    latest_usd_aed = float(market["usd_aed"].iloc[-1])

    st.sidebar.title("Treasury Risk Controls")
    horizon = st.sidebar.radio("Forecast & VaR Horizon", options=[30, 90], format_func=lambda h: f"{h} Business Days")
    ccy = st.sidebar.radio("Reporting Currency", options=["USD", "AED"])
    ccy_mult = 1.0 if ccy == "USD" else latest_usd_aed

    scenario_opts = data["scenarios"]["scenario_id"].tolist()
    scenario_labels = dict(zip(data["scenarios"]["scenario_id"], data["scenarios"]["scenario_name"]))
    selected_scenario = st.sidebar.selectbox(
        "Stress Scenario",
        options=scenario_opts,
        format_func=lambda sid: scenario_labels.get(sid, sid),
    )

    st.sidebar.divider()
    st.sidebar.caption(
        f"Warehouse: `{str(audit['backend']).upper()}`  \n"
        f"Market Spot As Of: `{pd.Timestamp(market['full_date'].max()).date()}`  \n"
        f"USD/AED Spot: `{latest_usd_aed:.4f}` | EUR/USD: `{float(market['eur_usd'].iloc[-1]):.4f}`  \n"
        f"Brent Spot: `${float(market['brent_oil'].iloc[-1]):.2f}` | 10Y: `{float(market['us_10y_yield'].iloc[-1]):.2f}%`  \n"
        f"Last Run: `{pd.Timestamp(audit['run_timestamp_utc']).strftime('%Y-%m-%d %H:%M UTC')}`"
    )

    st.title("Corporate Treasury Cash-Flow & Monte Carlo Risk Cockpit")
    st.caption(
        f"Kimball Star Schema (dbt) · Walk-Forward SARIMAX & Student-t GARCH(1,1) · "
        f"{int(audit['mc_paths_per_scenario']):,}-Path Correlated Simulation"
    )

    tab_exec, tab_fc, tab_mc, tab_dw = st.tabs(
        [
            "Executive Risk Summary",
            "Cash-Flow Forecasting (Walk-Forward)",
            "Volatility & Monte Carlo Engine",
            "Warehouse & Data Quality",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: EXECUTIVE RISK SUMMARY
    # ------------------------------------------------------------------
    with tab_exec:
        sub_mc = mc_sum[mc_sum["horizon_days"] == horizon].copy()
        sel_row = sub_mc[sub_mc["scenario_id"] == selected_scenario].iloc[0]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            f"{horizon}D Expected Net CF",
            _fmt_ccy(float(sel_row["expected_cf_usd"]) * ccy_mult, ccy),
            delta=_fmt_ccy(
                (float(sel_row["expected_cf_usd"]) - float(sel_row["base_expected_cf_usd"])) * ccy_mult,
                ccy,
            )
            if selected_scenario != "BASE_CASE"
            else "Baseline",
        )
        k2.metric(
            "95% Cash-Flow VaR",
            _fmt_ccy(float(sel_row["var_95_shortfall_usd"]) * ccy_mult, ccy),
            help="95th percentile liquidity shortfall relative to Base Case expected cash flow.",
        )
        k3.metric(
            "99% Cash-Flow VaR",
            _fmt_ccy(float(sel_row["var_99_shortfall_usd"]) * ccy_mult, ccy),
            help="99th percentile liquidity shortfall relative to Base Case expected cash flow.",
        )
        k4.metric(
            "99% Expected Shortfall (CVaR)",
            _fmt_ccy(float(sel_row["cvar_99_shortfall_usd"]) * ccy_mult, ccy),
            help="Conditional mean shortfall across worst 1% of Monte Carlo paths.",
        )
        k5.metric(
            "Net Deficit Probability",
            f"{float(sel_row['prob_net_deficit']) * 100:.2f}%",
            help="Probability that cumulative operating cash flow over the horizon turns negative.",
        )

        st.caption(
            f"99% CVaR Bootstrap 95% CI ({scenario_labels[selected_scenario]}): "
            f"[{_fmt_ccy(float(sel_row['cvar_99_ci_low_usd']) * ccy_mult, ccy)}, "
            f"{_fmt_ccy(float(sel_row['cvar_99_ci_high_usd']) * ccy_mult, ccy)}]"
        )

        c1, c2 = st.columns([1.25, 1.0])
        with c1:
            scen_plot = sub_mc.sort_values("cvar_99_shortfall_usd", ascending=True).copy()
            fig_scen = go.Figure()
            fig_scen.add_trace(
                go.Bar(
                    name="Expected Cash Flow",
                    y=scen_plot["scenario_name"],
                    x=scen_plot["expected_cf_usd"] * ccy_mult,
                    orientation="h",
                    marker_color=PALETTE["teal"],
                )
            )
            fig_scen.add_trace(
                go.Bar(
                    name="95% VaR (Shortfall)",
                    y=scen_plot["scenario_name"],
                    x=scen_plot["var_95_shortfall_usd"] * ccy_mult,
                    orientation="h",
                    marker_color=PALETTE["amber"],
                )
            )
            fig_scen.add_trace(
                go.Bar(
                    name="99% CVaR (Expected Shortfall)",
                    y=scen_plot["scenario_name"],
                    x=scen_plot["cvar_99_shortfall_usd"] * ccy_mult,
                    orientation="h",
                    marker_color=PALETTE["crimson"],
                )
            )
            fig_scen.update_layout(
                title=f"{horizon}-Business-Day Stress Scenario Comparison ({ccy})",
                barmode="group",
                xaxis_title=f"Cumulative Amount ({ccy})",
            )
            st.plotly_chart(_apply_plotly_style(fig_scen, 390), width="stretch")

        with c2:
            ccy_df = data["ccy_breakdown"].copy()
            ccy_agg = (
                ccy_df.groupby(["currency_code", "flow_type"], as_index=False)["net_amount_usd"].sum()
            )
            ccy_agg["display_amount"] = ccy_agg["net_amount_usd"] * ccy_mult
            fig_ccy = px.bar(
                ccy_agg,
                x="currency_code",
                y="display_amount",
                color="flow_type",
                color_discrete_map={"RECEIVABLE": PALETTE["teal"], "PAYABLE": PALETTE["crimson"]},
                title=f"Trailing 12M Cash Flows by Currency ({ccy} Eq.)",
                labels={"currency_code": "Currency", "display_amount": f"Amount ({ccy})"},
            )
            st.plotly_chart(_apply_plotly_style(fig_ccy, 390), width="stretch")

        st.subheader("Risk Factor & Stress Attribution Matrix")
        attr_df = sub_mc[
            [
                "scenario_name",
                "expected_cf_usd",
                "var_95_shortfall_usd",
                "var_99_shortfall_usd",
                "cvar_95_shortfall_usd",
                "cvar_99_shortfall_usd",
                "mean_fx_impact_usd",
                "mean_oil_impact_usd",
                "mean_rate_impact_usd",
                "prob_net_deficit",
            ]
        ].copy()
        money_cols = [
            "expected_cf_usd",
            "var_95_shortfall_usd",
            "var_99_shortfall_usd",
            "cvar_95_shortfall_usd",
            "cvar_99_shortfall_usd",
            "mean_fx_impact_usd",
            "mean_oil_impact_usd",
            "mean_rate_impact_usd",
        ]
        for col in money_cols:
            attr_df[col] = (attr_df[col] * ccy_mult).round(0)
        attr_df["prob_net_deficit"] = (attr_df["prob_net_deficit"] * 100.0).round(2)
        attr_df.columns = [
            "Scenario",
            f"Expected CF ({ccy})",
            f"95% VaR ({ccy})",
            f"99% VaR ({ccy})",
            f"95% CVaR ({ccy})",
            f"99% CVaR ({ccy})",
            f"Mean FX Impact ({ccy})",
            f"Mean Oil Impact ({ccy})",
            f"Mean Rate Impact ({ccy})",
            "Deficit Prob (%)",
        ]
        st.dataframe(attr_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: CASH-FLOW FORECASTING (WALK-FORWARD)
    # ------------------------------------------------------------------
    with tab_fc:
        st.markdown(
            '<div class="section-note">Expanding-window walk-forward validation with strictly causal calendar and lagged macro regressors (no future leakage or random splits).</div>',
            unsafe_allow_html=True,
        )

        fwd_df = data["sarimax_fwd"].head(horizon).copy()
        hist_tail = treasury.tail(120).copy()

        fig_fwd = go.Figure()
        fig_fwd.add_trace(
            go.Scatter(
                x=hist_tail["full_date"],
                y=hist_tail["net_cashflow_usd"] * ccy_mult,
                name="Historical Net Cash Flow",
                line=dict(color=PALETTE["slate"], width=1.6),
            )
        )
        fig_fwd.add_trace(
            go.Scatter(
                x=pd.concat([fwd_df["forecast_date"], fwd_df["forecast_date"][::-1]]),
                y=pd.concat([fwd_df["p95_usd"], fwd_df["p05_usd"][::-1]]) * ccy_mult,
                fill="toself",
                fillcolor=PALETTE["band_outer"],
                line=dict(color="rgba(0,0,0,0)"),
                name="SARIMAX 90% Interval (P05-P95)",
            )
        )
        fig_fwd.add_trace(
            go.Scatter(
                x=pd.concat([fwd_df["forecast_date"], fwd_df["forecast_date"][::-1]]),
                y=pd.concat([fwd_df["p75_usd"], fwd_df["p25_usd"][::-1]]) * ccy_mult,
                fill="toself",
                fillcolor=PALETTE["band_inner"],
                line=dict(color="rgba(0,0,0,0)"),
                name="SARIMAX IQR (P25-P75)",
            )
        )
        fig_fwd.add_trace(
            go.Scatter(
                x=fwd_df["forecast_date"],
                y=fwd_df["point_forecast_usd"] * ccy_mult,
                name="SARIMAX Point Forecast",
                line=dict(color=PALETTE["navy"], width=2.2),
            )
        )
        fig_fwd.update_layout(
            title=f"Daily Net Treasury Cash Flow: Recent History & {horizon}D Forward SARIMAX Forecast ({ccy})",
            yaxis_title=f"Daily Net Cash Flow ({ccy})",
        )
        st.plotly_chart(_apply_plotly_style(fig_fwd, 400), width="stretch")

        bt_m = data["sarimax_metrics"]
        bt_h = bt_m[bt_m["horizon_days"] == horizon].copy()

        c_left, c_right = st.columns([1.0, 1.3])
        with c_left:
            st.subheader(f"Walk-Forward Benchmark ({horizon}D Horizon)")
            agg = (
                bt_h.groupby("model_name", as_index=False)
                .agg(
                    folds=("fold_id", "count"),
                    mean_rmse=("daily_rmse_usd", "mean"),
                    mean_mae=("daily_mae_usd", "mean"),
                    mean_cum_abs_err=("cum_error_usd", lambda s: float(np.mean(np.abs(s)))),
                    coverage_95=("coverage_95", "mean"),
                )
                .sort_values("mean_rmse")
            )
            agg["mean_rmse"] = (agg["mean_rmse"] * ccy_mult).round(0)
            agg["mean_mae"] = (agg["mean_mae"] * ccy_mult).round(0)
            agg["mean_cum_abs_err"] = (agg["mean_cum_abs_err"] * ccy_mult).round(0)
            agg["coverage_95"] = (agg["coverage_95"] * 100.0).round(1)
            agg.columns = [
                "Model",
                "Folds",
                f"OOS Daily RMSE ({ccy})",
                f"OOS Daily MAE ({ccy})",
                f"Mean Abs Cum Err ({ccy})",
                "95% PI Cov (%)",
            ]
            st.dataframe(agg, width="stretch", hide_index=True)

            s_stats = data["sarimax_model"].iloc[0]
            st.caption(
                f"Full-Sample SARIMAX Estimated Sensitivities: "
                f"Brent Freight Beta = `{_fmt_ccy(float(s_stats['brent_beta_usd_per_dollar_mwf']) * ccy_mult, ccy)}` per $1/bbl (MWF) | "
                f"3M Rate Month-End Beta = `{_fmt_ccy(float(s_stats['rate_beta_usd_per_100bps_monthend']) * ccy_mult, ccy)}` per +100 bps"
            )

        with c_right:
            preds = data["sarimax_preds"]
            fold_ids = sorted(preds[preds["horizon_days"] == horizon]["fold_id"].unique())
            selected_fold = st.selectbox(
                f"Inspect Out-of-Sample Walk-Forward Fold ({horizon}D)",
                options=fold_ids,
                index=len(fold_ids) - 1,
            )
            fold_df = preds[
                (preds["horizon_days"] == horizon)
                & (preds["fold_id"] == selected_fold)
                & (preds["model_name"].isin(["SARIMAX", "Rolling_Mean_21D"]))
            ].copy()
            sar_fold = fold_df[fold_df["model_name"] == "SARIMAX"]
            rm_fold = fold_df[fold_df["model_name"] == "Rolling_Mean_21D"]

            fig_fold = go.Figure()
            fig_fold.add_trace(
                go.Scatter(
                    x=sar_fold["forecast_date"],
                    y=sar_fold["actual_usd"] * ccy_mult,
                    name="Realized OOS Cash Flow",
                    line=dict(color=PALETTE["slate"], width=2.0),
                )
            )
            fig_fold.add_trace(
                go.Scatter(
                    x=sar_fold["forecast_date"],
                    y=sar_fold["predicted_usd"] * ccy_mult,
                    name="SARIMAX OOS Forecast",
                    line=dict(color=PALETTE["navy"], width=2.0),
                )
            )
            fig_fold.add_trace(
                go.Scatter(
                    x=rm_fold["forecast_date"],
                    y=rm_fold["predicted_usd"] * ccy_mult,
                    name="21D Rolling Mean",
                    line=dict(color=PALETTE["amber"], width=1.4, dash="dot"),
                )
            )
            fig_fold.update_layout(
                title=f"Fold {selected_fold} Out-of-Sample Fit (Origin: {sar_fold['origin_date'].iloc[0]})",
                yaxis_title=f"Daily Net CF ({ccy})",
            )
            st.plotly_chart(_apply_plotly_style(fig_fold, 350), width="stretch")

        with st.expander("Stationarity (ADF / KPSS) & Heteroskedasticity (ARCH-LM) Diagnostics"):
            diag_disp = data["diagnostics"][
                [
                    "series_name",
                    "transformation",
                    "n_obs",
                    "adf_pvalue",
                    "kpss_pvalue",
                    "ljung_box_p10",
                    "arch_lm_p5",
                    "stationarity_conclusion",
                ]
            ].copy()
            for pcol in ("adf_pvalue", "kpss_pvalue", "ljung_box_p10", "arch_lm_p5"):
                diag_disp[pcol] = diag_disp[pcol].map(lambda x: f"{x:.4g}")
            st.dataframe(diag_disp, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: VOLATILITY & MONTE CARLO ENGINE
    # ------------------------------------------------------------------
    with tab_mc:
        p_sub = mc_paths[
            (mc_paths["horizon_days"] == horizon) & (mc_paths["scenario_id"] == selected_scenario)
        ].copy()
        sel_row = mc_sum[
            (mc_sum["horizon_days"] == horizon) & (mc_sum["scenario_id"] == selected_scenario)
        ].iloc[0]

        m_left, m_right = st.columns([1.15, 1.0])
        with m_left:
            cf_vals = p_sub["cum_cashflow_usd"].to_numpy() * ccy_mult
            p05_cf = float(sel_row["p05_cf_usd"]) * ccy_mult
            p01_cf = float(sel_row["p01_cf_usd"]) * ccy_mult
            exp_cf = float(sel_row["expected_cf_usd"]) * ccy_mult

            fig_hist = go.Figure()
            fig_hist.add_trace(
                go.Histogram(
                    x=cf_vals,
                    nbinsx=65,
                    name="Simulated Paths",
                    marker_color=PALETTE["navy"],
                    opacity=0.80,
                )
            )
            fig_hist.add_vrect(
                x0=float(np.min(cf_vals)),
                x1=p01_cf,
                fillcolor=PALETTE["tail_fill"],
                line_width=0,
                annotation_text="Worst 1% Tail (CVaR99)",
                annotation_position="top left",
            )
            fig_hist.add_vline(x=exp_cf, line_color=PALETTE["teal"], line_width=2.0, annotation_text="Mean")
            fig_hist.add_vline(
                x=p05_cf, line_color=PALETTE["amber"], line_dash="dash", line_width=1.8, annotation_text="P05"
            )
            fig_hist.add_vline(
                x=p01_cf, line_color=PALETTE["crimson"], line_dash="dash", line_width=2.0, annotation_text="P01"
            )
            fig_hist.update_layout(
                title=f"10,000-Path Cumulative Cash Flow Distribution — {scenario_labels[selected_scenario]} ({horizon}D)",
                xaxis_title=f"Cumulative {horizon}D Net Cash Flow ({ccy})",
                yaxis_title="Simulated Path Count",
            )
            st.plotly_chart(_apply_plotly_style(fig_hist, 390), width="stretch")

        with m_right:
            fan_sub = mc_fan[
                (mc_fan["horizon_days"] == horizon) & (mc_fan["scenario_id"] == selected_scenario)
            ].copy()
            fig_fan = go.Figure()
            fig_fan.add_trace(
                go.Scatter(
                    x=pd.concat([fan_sub["forecast_date"], fan_sub["forecast_date"][::-1]]),
                    y=pd.concat([fan_sub["cum_p95_usd"], fan_sub["cum_p01_usd"][::-1]]) * ccy_mult,
                    fill="toself",
                    fillcolor=PALETTE["band_outer"],
                    line=dict(color="rgba(0,0,0,0)"),
                    name="P01 - P95 Envelope",
                )
            )
            fig_fan.add_trace(
                go.Scatter(
                    x=pd.concat([fan_sub["forecast_date"], fan_sub["forecast_date"][::-1]]),
                    y=pd.concat([fan_sub["cum_p75_usd"], fan_sub["cum_p25_usd"][::-1]]) * ccy_mult,
                    fill="toself",
                    fillcolor=PALETTE["band_inner"],
                    line=dict(color="rgba(0,0,0,0)"),
                    name="P25 - P75 Envelope",
                )
            )
            fig_fan.add_trace(
                go.Scatter(
                    x=fan_sub["forecast_date"],
                    y=fan_sub["cum_p50_usd"] * ccy_mult,
                    name="Median Path (P50)",
                    line=dict(color=PALETTE["navy"], width=2.2),
                )
            )
            fig_fan.add_trace(
                go.Scatter(
                    x=fan_sub["forecast_date"],
                    y=fan_sub["cum_p05_usd"] * ccy_mult,
                    name="5th Percentile (P05)",
                    line=dict(color=PALETTE["amber"], width=1.6, dash="dash"),
                )
            )
            fig_fan.add_trace(
                go.Scatter(
                    x=fan_sub["forecast_date"],
                    y=fan_sub["cum_p01_usd"] * ccy_mult,
                    name="1st Percentile (P01)",
                    line=dict(color=PALETTE["crimson"], width=1.8, dash="dot"),
                )
            )
            fig_fan.update_layout(
                title=f"Cumulative Liquidity Fan Chart ({horizon}D, {ccy})",
                yaxis_title=f"Cumulative Cash Flow ({ccy})",
            )
            st.plotly_chart(_apply_plotly_style(fig_fan, 390), width="stretch")

        v_left, v_right = st.columns([1.3, 1.0])
        with v_left:
            g_factors = sorted(data["garch_vol"]["factor"].unique())
            sel_factor = st.selectbox("GARCH(1,1) Student-t Volatility Factor", options=g_factors)
            g_sub = data["garch_vol"][data["garch_vol"]["factor"] == sel_factor].tail(500).copy()
            fig_vol = go.Figure()
            fig_vol.add_trace(
                go.Scatter(
                    x=g_sub["full_date"],
                    y=g_sub["realized_20d_vol_ann_pct"],
                    name="20D Realized Vol (%)",
                    line=dict(color=PALETTE["muted"], width=1.3),
                )
            )
            fig_vol.add_trace(
                go.Scatter(
                    x=g_sub["full_date"],
                    y=g_sub["garch_cond_vol_ann_pct"],
                    name="GARCH(1,1)-t Cond. Vol (%)",
                    line=dict(color=PALETTE["navy"], width=2.0),
                )
            )
            fig_vol.add_trace(
                go.Scatter(
                    x=g_sub["full_date"],
                    y=g_sub["ewma_vol_ann_pct"],
                    name="EWMA (0.94) Vol (%)",
                    line=dict(color=PALETTE["amber"], width=1.3, dash="dot"),
                )
            )
            fig_vol.update_layout(
                title=f"{sel_factor.upper()} Annualized Conditional Volatility (Last 500 Business Days)",
                yaxis_title="Annualized Volatility (%)",
            )
            st.plotly_chart(_apply_plotly_style(fig_vol, 340), width="stretch")

        with v_right:
            corr_raw = data["mc_corr"].set_index("factor")
            fig_corr = px.imshow(
                corr_raw.round(2),
                text_auto=True,
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu_r",
                title="Calibrated Cross-Asset Residual Correlation Matrix",
            )
            st.plotly_chart(_apply_plotly_style(fig_corr, 390), width="stretch")

        st.subheader("GARCH(1,1) Parameter Calibration & Out-of-Sample Kupiec POF Backtest")
        garch_merged = data["garch_params"].merge(data["garch_bt"], on="factor")
        garch_disp = garch_merged[
            [
                "factor",
                "alpha",
                "beta",
                "persistence",
                "nu_dof",
                "last_cond_vol_ann_pct",
                "aic_student_t",
                "aic_normal",
                "qlike_garch_t",
                "var99_breach_rate",
                "kupiec_pval_99",
                "ewma_var99_breach_rate",
                "ewma_kupiec_pval_99",
            ]
        ].copy()
        for c in ("alpha", "beta", "persistence", "qlike_garch_t", "kupiec_pval_99"):
            garch_disp[c] = garch_disp[c].round(4)
        garch_disp["ewma_kupiec_pval_99"] = garch_disp["ewma_kupiec_pval_99"].map(lambda x: f"{x:.2e}")
        garch_disp["var99_breach_rate"] = (garch_disp["var99_breach_rate"] * 100.0).round(2)
        garch_disp["ewma_var99_breach_rate"] = (garch_disp["ewma_var99_breach_rate"] * 100.0).round(2)
        garch_disp["nu_dof"] = garch_disp["nu_dof"].round(2)
        garch_disp["last_cond_vol_ann_pct"] = garch_disp["last_cond_vol_ann_pct"].round(2)
        garch_disp["aic_student_t"] = garch_disp["aic_student_t"].round(1)
        garch_disp["aic_normal"] = garch_disp["aic_normal"].round(1)
        st.dataframe(garch_disp, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: WAREHOUSE & DATA QUALITY
    # ------------------------------------------------------------------
    with tab_dw:
        d1, d2 = st.columns([1.0, 1.3])
        with d1:
            st.subheader("Kimball Star Schema Inventory")
            st.dataframe(data["table_counts"], width="stretch", hide_index=True)
        with d2:
            st.subheader("Pipeline Run Audit")
            st.dataframe(data["audit"], width="stretch", hide_index=True)

        st.subheader("Latest Settlement Transactions (`marts.fct_cashflow_transactions`)")
        st.dataframe(data["recent_txns"], width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
