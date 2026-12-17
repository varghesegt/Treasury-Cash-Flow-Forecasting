import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
import db


st.set_page_config(page_title="Treasury Cash-Flow & Risk", layout="wide")


def fmt(val, ccy):
    sign = "-" if val < 0 else ""
    v = abs(val)
    if v >= 1e6:
        return f"{sign}{ccy} {v / 1e6:,.2f}M"
    if v >= 1e3:
        return f"{sign}{ccy} {v / 1e3:,.1f}K"
    return f"{sign}{ccy} {v:,.0f}"


@st.cache_data(ttl=120)
def get_tables(backend):
    return {
        "audit": db.read_sql("SELECT * FROM quant.pipeline_run_audit ORDER BY run_timestamp_utc DESC LIMIT 1", backend),
        "treas": db.read_sql("SELECT * FROM marts.fct_treasury_daily ORDER BY full_date", backend),
        "mkt": db.read_sql("SELECT * FROM marts.fct_market_daily ORDER BY full_date", backend),
        "scenarios": db.read_sql("SELECT * FROM marts.dim_scenario ORDER BY scenario_id", backend),
        "mc_sum": db.read_sql("SELECT * FROM quant.mc_risk_summary", backend),
        "mc_paths": db.read_sql("SELECT * FROM quant.mc_path_outcomes", backend),
        "mc_fan": db.read_sql("SELECT * FROM quant.mc_sample_fan_paths ORDER BY horizon_days, scenario_id, step_ahead", backend),
        "mc_corr": db.read_sql("SELECT * FROM quant.mc_correlation_matrix", backend),
        "sar_bt": db.read_sql("SELECT * FROM quant.sarimax_backtest_metrics", backend),
        "sar_preds": db.read_sql("SELECT * FROM quant.sarimax_backtest_predictions", backend),
        "sar_fwd": db.read_sql("SELECT * FROM quant.sarimax_forward_forecast ORDER BY step_ahead", backend),
        "g_params": db.read_sql("SELECT * FROM quant.garch_params", backend),
        "g_vol": db.read_sql("SELECT * FROM quant.garch_vol_series ORDER BY factor, full_date", backend),
        "g_bt": db.read_sql("SELECT * FROM quant.garch_backtest", backend),
        "diag": db.read_sql("SELECT * FROM quant.series_diagnostics", backend),
        "ccy_mix": db.read_sql(
            """
            SELECT currency_code, flow_type, sum(signed_amount_usd) AS net_usd
            FROM marts.fct_cashflows
            WHERE settlement_date >= (SELECT max(settlement_date) - interval '365 days' FROM marts.fct_cashflows)
            GROUP BY 1, 2
            """,
            backend,
        ),
        "counts": db.read_sql(
            """
            SELECT 'dim_date' AS tbl, count(*) AS rows FROM marts.dim_date
            UNION ALL SELECT 'dim_currency', count(*) FROM marts.dim_currency
            UNION ALL SELECT 'dim_counterparty', count(*) FROM marts.dim_counterparty
            UNION ALL SELECT 'dim_scenario', count(*) FROM marts.dim_scenario
            UNION ALL SELECT 'fct_cashflows', count(*) FROM marts.fct_cashflows
            UNION ALL SELECT 'fct_market_daily', count(*) FROM marts.fct_market_daily
            UNION ALL SELECT 'fct_treasury_daily', count(*) FROM marts.fct_treasury_daily
            UNION ALL SELECT 'quant.mc_path_outcomes', count(*) FROM quant.mc_path_outcomes
            """,
            backend,
        ),
        "txns": db.read_sql(
            """
            SELECT f.settlement_date, f.txn_id, f.entity_code, cp.counterparty_name,
                   f.flow_type, f.category, f.currency_code,
                   round(f.signed_amount_ccy, 2) AS amount_ccy,
                   round(f.fx_rate_to_usd, 4) AS fx_rate,
                   round(f.signed_amount_usd, 2) AS amount_usd
            FROM marts.fct_cashflows f
            JOIN marts.dim_counterparty cp ON f.counterparty_key = cp.counterparty_key
            ORDER BY f.settlement_date DESC, f.txn_id DESC
            LIMIT 100
            """,
            backend,
        ),
    }


def main():
    try:
        d = get_tables(config.BACKEND)
    except Exception as e:
        st.error(f"Warehouse tables missing ({e}). Run `python run_pipeline.py` first.")
        st.stop()

    treas = d["treas"]
    mkt = d["mkt"]
    mc_sum = d["mc_sum"]
    mc_paths = d["mc_paths"]
    mc_fan = d["mc_fan"]
    audit = d["audit"].iloc[0]
    aed_spot = float(mkt["usd_aed"].iloc[-1])

    st.sidebar.header("Controls")
    horizon = st.sidebar.radio("Horizon", [30, 90], format_func=lambda x: f"{x} Business Days")
    ccy = st.sidebar.radio("Currency", ["USD", "AED"])
    mult = 1.0 if ccy == "USD" else aed_spot

    scen_names = dict(zip(d["scenarios"]["scenario_id"], d["scenarios"]["scenario_name"]))
    scen_id = st.sidebar.selectbox("Scenario", list(scen_names.keys()), format_func=lambda s: scen_names[s])

    st.sidebar.write("---")
    st.sidebar.caption(
        f"Data up to `{pd.Timestamp(mkt['full_date'].max()).date()}`\n\n"
        f"USD/AED: `{aed_spot:.4f}` | EUR/USD: `{float(mkt['eur_usd'].iloc[-1]):.4f}`\n\n"
        f"Brent: `${float(mkt['brent_oil'].iloc[-1]):.2f}` | US 10Y: `{float(mkt['us_10y_yield'].iloc[-1]):.2f}%`"
    )

    st.title("Treasury Cash-Flow Forecasting & Monte Carlo Risk")
    st.caption(f"Backend: {audit['backend']} | SARIMAX + GARCH(1,1)-t | {int(audit['mc_paths']):,} MC paths")

    t1, t2, t3, t4 = st.tabs(["Summary & Scenarios", "SARIMAX Forecast", "Monte Carlo & GARCH", "Warehouse Tables"])

    with t1:
        sub = mc_sum[mc_sum["horizon_days"] == horizon].copy()
        row = sub[sub["scenario_id"] == scen_id].iloc[0]

        c1, c2, c3, c4, c5 = st.columns(5)
        delta = None
        if scen_id != "BASE_CASE":
            delta = fmt((float(row["expected_cf_usd"]) - float(row["base_expected_cf_usd"])) * mult, ccy)

        c1.metric(f"{horizon}D Expected Net CF", fmt(float(row["expected_cf_usd"]) * mult, ccy), delta=delta)
        c2.metric("95% VaR (Shortfall)", fmt(float(row["var_95_shortfall_usd"]) * mult, ccy))
        c3.metric("99% VaR (Shortfall)", fmt(float(row["var_99_shortfall_usd"]) * mult, ccy))
        c4.metric("99% CVaR (Exp. Shortfall)", fmt(float(row["cvar_99_shortfall_usd"]) * mult, ccy))
        c5.metric("Deficit Prob", f"{float(row['prob_net_deficit']) * 100:.2f}%")

        left, right = st.columns([1.2, 1.0])
        with left:
            p_df = sub.sort_values("cvar_99_shortfall_usd")
            fig = go.Figure()
            fig.add_bar(name="Expected CF", y=p_df["scenario_name"], x=p_df["expected_cf_usd"] * mult, orientation="h")
            fig.add_bar(name="95% VaR", y=p_df["scenario_name"], x=p_df["var_95_shortfall_usd"] * mult, orientation="h")
            fig.add_bar(name="99% CVaR", y=p_df["scenario_name"], x=p_df["cvar_99_shortfall_usd"] * mult, orientation="h")
            fig.update_layout(title=f"{horizon}D Stress Scenarios ({ccy})", barmode="group", template="plotly_white", height=370)
            st.plotly_chart(fig, width="stretch")

        with right:
            mix = d["ccy_mix"].copy()
            mix["amount"] = mix["net_usd"] * mult
            fig2 = px.bar(mix, x="currency_code", y="amount", color="flow_type", title=f"Trailing 12M by Currency ({ccy})", template="plotly_white", height=370)
            st.plotly_chart(fig2, width="stretch")

        st.subheader("Scenario Breakdown")
        tbl = sub[[
            "scenario_name", "expected_cf_usd", "var_95_shortfall_usd", "var_99_shortfall_usd",
            "cvar_95_shortfall_usd", "cvar_99_shortfall_usd", "mean_fx_impact_usd",
            "mean_oil_impact_usd", "mean_rate_impact_usd", "prob_net_deficit",
        ]].copy()
        for col in tbl.columns[1:-1]:
            tbl[col] = (tbl[col] * mult).round(0)
        tbl["prob_net_deficit"] = (tbl["prob_net_deficit"] * 100).round(2)
        st.dataframe(tbl, width="stretch", hide_index=True)

    with t2:
        fwd = d["sar_fwd"].head(horizon)
        hist = treas.tail(120)

        fig_fc = go.Figure()
        fig_fc.add_scatter(x=hist["full_date"], y=hist["net_cashflow_usd"] * mult, name="Actual")
        fig_fc.add_scatter(
            x=pd.concat([fwd["forecast_date"], fwd["forecast_date"][::-1]]),
            y=pd.concat([fwd["p95_usd"], fwd["p05_usd"][::-1]]) * mult,
            fill="toself", fillcolor="rgba(31,119,180,0.15)", line=dict(color="rgba(0,0,0,0)"), name="90% CI",
        )
        fig_fc.add_scatter(x=fwd["forecast_date"], y=fwd["point_forecast_usd"] * mult, name="SARIMAX Forecast")
        fig_fc.update_layout(title=f"Daily Net Cash Flow & {horizon}D Forecast ({ccy})", template="plotly_white", height=370)
        st.plotly_chart(fig_fc, width="stretch")

        ca, cb = st.columns([1.0, 1.2])
        with ca:
            st.subheader("Walk-Forward Benchmark")
            bt_h = d["sar_bt"][d["sar_bt"]["horizon_days"] == horizon]
            agg = bt_h.groupby("model_name", as_index=False).agg(
                folds=("fold_id", "count"),
                rmse=("daily_rmse_usd", "mean"),
                mae=("daily_mae_usd", "mean"),
                cov_95=("coverage_95", "mean"),
            ).sort_values("rmse")
            agg["rmse"] = (agg["rmse"] * mult).round(0)
            agg["mae"] = (agg["mae"] * mult).round(0)
            agg["cov_95"] = (agg["cov_95"] * 100).round(1)
            st.dataframe(agg, width="stretch", hide_index=True)

        with cb:
            preds = d["sar_preds"]
            folds = sorted(preds[preds["horizon_days"] == horizon]["fold_id"].unique())
            fid = st.selectbox("Fold to inspect", folds, index=len(folds) - 1)
            fs = preds[(preds["horizon_days"] == horizon) & (preds["fold_id"] == fid)]
            s_f = fs[fs["model_name"] == "SARIMAX"]
            r_f = fs[fs["model_name"] == "Rolling_Mean_21D"]

            fig_f = go.Figure()
            fig_f.add_scatter(x=s_f["forecast_date"], y=s_f["actual_usd"] * mult, name="Actual")
            fig_f.add_scatter(x=s_f["forecast_date"], y=s_f["predicted_usd"] * mult, name="SARIMAX")
            fig_f.add_scatter(x=r_f["forecast_date"], y=r_f["predicted_usd"] * mult, name="Rolling 21D", line=dict(dash="dot"))
            fig_f.update_layout(title=f"OOS Fold {fid}", template="plotly_white", height=310)
            st.plotly_chart(fig_f, width="stretch")

        with st.expander("ADF / KPSS & ARCH-LM diagnostics"):
            st.dataframe(d["diag"], width="stretch", hide_index=True)

    with t3:
        p_sub = mc_paths[(mc_paths["horizon_days"] == horizon) & (mc_paths["scenario_id"] == scen_id)]
        s_row = mc_sum[(mc_sum["horizon_days"] == horizon) & (mc_sum["scenario_id"] == scen_id)].iloc[0]

        m1, m2 = st.columns(2)
        with m1:
            fig_h = px.histogram(
                x=p_sub["cum_cashflow_usd"].to_numpy() * mult, nbins=60,
                title=f"10,000 Paths — {scen_names[scen_id]} ({horizon}D)",
                labels={"x": f"Cumulative Cash Flow ({ccy})"}, template="plotly_white",
            )
            fig_h.add_vline(x=float(s_row["expected_cf_usd"]) * mult, line_color="green", annotation_text="Mean")
            fig_h.add_vline(x=float(s_row["p05_cf_usd"]) * mult, line_color="orange", line_dash="dash", annotation_text="P05")
            fig_h.add_vline(x=float(s_row["p01_cf_usd"]) * mult, line_color="red", line_dash="dash", annotation_text="P01")
            fig_h.update_layout(height=360)
            st.plotly_chart(fig_h, width="stretch")

        with m2:
            fan = mc_fan[(mc_fan["horizon_days"] == horizon) & (mc_fan["scenario_id"] == scen_id)]
            fig_fan = go.Figure()
            fig_fan.add_scatter(
                x=pd.concat([fan["forecast_date"], fan["forecast_date"][::-1]]),
                y=pd.concat([fan["cum_p95_usd"], fan["cum_p01_usd"][::-1]]) * mult,
                fill="toself", fillcolor="rgba(31,119,180,0.15)", line=dict(color="rgba(0,0,0,0)"), name="P01 - P95",
            )
            fig_fan.add_scatter(x=fan["forecast_date"], y=fan["cum_p50_usd"] * mult, name="Median")
            fig_fan.add_scatter(x=fan["forecast_date"], y=fan["cum_p05_usd"] * mult, name="P05", line=dict(dash="dash"))
            fig_fan.add_scatter(x=fan["forecast_date"], y=fan["cum_p01_usd"] * mult, name="P01", line=dict(dash="dot", color="red"))
            fig_fan.update_layout(title=f"Cumulative Fan Chart ({horizon}D)", template="plotly_white", height=360)
            st.plotly_chart(fig_fan, width="stretch")

        v1, v2 = st.columns([1.2, 1.0])
        with v1:
            fac = st.selectbox("GARCH Factor", sorted(d["g_vol"]["factor"].unique()))
            vs = d["g_vol"][d["g_vol"]["factor"] == fac].tail(500)
            fig_v = go.Figure()
            fig_v.add_scatter(x=vs["full_date"], y=vs["realized_20d_ann_pct"], name="20D Realized")
            fig_v.add_scatter(x=vs["full_date"], y=vs["garch_vol_ann_pct"], name="GARCH(1,1)-t")
            fig_v.add_scatter(x=vs["full_date"], y=vs["ewma_vol_ann_pct"], name="EWMA (0.94)", line=dict(dash="dot"))
            fig_v.update_layout(title=f"{fac} Annualized Vol (%)", template="plotly_white", height=330)
            st.plotly_chart(fig_v, width="stretch")

        with v2:
            corr = d["mc_corr"].set_index("factor")
            fig_c = px.imshow(corr.round(2), text_auto=True, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", title="Correlation Matrix", height=370)
            st.plotly_chart(fig_c, width="stretch")

        st.subheader("GARCH(1,1) Params & Out-of-Sample VaR Check")
        st.dataframe(d["g_params"].merge(d["g_bt"], on="factor"), width="stretch", hide_index=True)

    with t4:
        a, b = st.columns(2)
        with a:
            st.subheader("Star Schema Row Counts")
            st.dataframe(d["counts"], width="stretch", hide_index=True)
        with b:
            st.subheader("Last Run")
            st.dataframe(d["audit"], width="stretch", hide_index=True)

        st.subheader("Latest Transactions (fct_cashflows)")
        st.dataframe(d["txns"], width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
