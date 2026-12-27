"""Interactive Streamlit dashboard for demand, hierarchy, drift, and inventory."""
import json
import sys
from pathlib import Path

# Ensure the repository root is importable when Streamlit launches this file
# directly from the src/ directory (as it does on Streamlit Community Cloud).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.inventory.calculate import calculate_inventory


st.set_page_config(page_title="Demand Forecasting Portfolio", layout="wide")
st.title("Hierarchical Demand Forecasting")

root = PROJECT_ROOT
processed = root / "data" / "processed"

required = [
    root / "data" / "raw" / "demand.csv",
    processed / "forecasts_bottom_level.csv",
    processed / "forecasts_hierarchy.csv",
    processed / "metrics.csv",
]
missing = [str(path.relative_to(root)) for path in required if not path.exists()]
if missing:
    st.info("Generate data and run the pipeline first:")
    st.code("python -m src.generate_data --days 210\npython -m src.run_pipeline --horizon 14")
    st.stop()


def read_csv(path: Path, parse_dates=None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, parse_dates=parse_dates)
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
        return pd.DataFrame()


actual = read_csv(root / "data" / "raw" / "demand.csv", ["ds"])
bottom = read_csv(processed / "forecasts_bottom_level.csv", ["ds"])
hierarchy = read_csv(processed / "forecasts_hierarchy.csv", ["ds"])
metrics = read_csv(processed / "metrics.csv")
leaderboard = read_csv(processed / "leaderboard.csv")
feature_drift = read_csv(processed / "feature_drift.csv")
inventory = read_csv(processed / "inventory_recommendations.csv")
performance = read_csv(processed / "forecast_performance.csv")
performance_alerts = read_csv(processed / "forecast_performance_alerts.csv")
drift_history = read_csv(processed / "drift_history.csv")
forecast_history = read_csv(processed / "forecast_history.csv")
reconciliation = read_csv(processed / "reconciliation_validation.csv")

drift_path = processed / "drift_report.json"
drift = {}
if drift_path.exists():
    try:
        drift = json.loads(drift_path.read_text(encoding="utf-8"))
    except Exception as exc:
        st.warning(f"Could not read drift report: {exc}")

if actual.empty or hierarchy.empty:
    st.error("Required project data is present but empty. Run the pipeline.")
    st.stop()

regions = sorted(actual["region"].dropna().unique()) if "region" in actual else []
stores = sorted(actual["store"].dropna().unique()) if "store" in actual else []
skus = sorted(actual["sku"].dropna().unique()) if "sku" in actual else []

st.sidebar.header("Global filters")
region_filter = st.sidebar.selectbox("Region", ["All"] + regions)
store_options = (
    sorted(actual.loc[actual["region"] == region_filter, "store"].unique())
    if region_filter != "All"
    else stores
)
store_filter = st.sidebar.selectbox("Store", ["All"] + store_options)
sku_options = (
    sorted(actual.loc[actual["store"] == store_filter, "sku"].unique())
    if store_filter != "All"
    else skus
)
sku_filter = st.sidebar.selectbox("SKU", ["All"] + sku_options)

filtered_actual = actual.copy()
if region_filter != "All":
    filtered_actual = filtered_actual[filtered_actual["region"] == region_filter]
if store_filter != "All":
    filtered_actual = filtered_actual[filtered_actual["store"] == store_filter]
if sku_filter != "All":
    filtered_actual = filtered_actual[filtered_actual["sku"] == sku_filter]

page = st.sidebar.radio("Pages", [
    "Executive Overview",
    "Demand Forecasting",
    "Hierarchical Analysis",
    "Model Comparison",
    "Drift Monitoring",
    "Inventory Planning",
])

if page == "Executive Overview":
    company = hierarchy[hierarchy["level"] == "COMPANY"] if "level" in hierarchy else pd.DataFrame()
    forecast_total = float(company["forecast"].sum()) if not company.empty else 0.0
    drift_alerts = (
        int(feature_drift["severity"].ne("OK").sum())
        if not feature_drift.empty and "severity" in feature_drift
        else int(drift.get("alert", False))
    )
    risk_items = (
        int(inventory["recommended_replenishment"].gt(0).sum())
        if not inventory.empty and "recommended_replenishment" in inventory
        else 0
    )
    selected_model = (
        str(metrics.iloc[0]["selected_model"])
        if not metrics.empty and "selected_model" in metrics
        else "Unavailable"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total forecast", f"{forecast_total:,.0f}")
    c2.metric("Selected model", selected_model)
    c3.metric("Inventory risk items", risk_items)
    c4.metric("Drift alerts", drift_alerts)
    if not company.empty:
        st.subheader("Company forecast")
        st.plotly_chart(
            px.area(company, x="ds", y="forecast", title="Future company demand"),
            use_container_width=True,
        )
    if not leaderboard.empty:
        st.subheader("Model performance")
        st.dataframe(leaderboard, use_container_width=True)

elif page == "Demand Forecasting":
    if filtered_actual.empty:
        st.info("No actual data matches the selected filters.")
    else:
        if store_filter != "All":
            selected_store = store_filter
        else:
            selected_store = st.selectbox("Detail store", sorted(filtered_actual["store"].unique()))
        sku_choices = sorted(
            actual.loc[actual["store"] == selected_store, "sku"].unique()
        )
        selected_sku = st.selectbox("Detail SKU", sku_choices)
        horizon_days = max(1, int(bottom["ds"].nunique())) if not bottom.empty else 1
        horizon = st.slider("Horizon preview", 1, horizon_days, horizon_days)
        series = actual[
            (actual["store"] == selected_store) & (actual["sku"] == selected_sku)
        ].tail(56)
        uid = f"{selected_store}__{selected_sku}"
        future = bottom[
            (bottom["unique_id"] == uid)
        ].sort_values("ds").head(horizon)
        fig = px.line(series, x="ds", y="y", title=f"{selected_store} · {selected_sku}: actual and forecast")
        if not future.empty:
            fig.add_scatter(
                x=future["ds"], y=future["forecast"],
                mode="lines+markers", name="Forecast",
            )
        st.plotly_chart(fig, use_container_width=True)
        st.download_button(
            "Download bottom-level forecasts",
            bottom.to_csv(index=False),
            "forecasts_bottom_level.csv",
        )

elif page == "Hierarchical Analysis":
    level = st.selectbox("Hierarchy level", ["COMPANY", "REGION", "STORE", "SKU_STORE"])
    selected = hierarchy[hierarchy["level"] == level] if "level" in hierarchy else pd.DataFrame()
    if region_filter != "All" and "region" in selected:
        selected = selected[(selected["region"] == region_filter) | (selected["region"] == "ALL")]
    if store_filter != "All" and "store" in selected:
        selected = selected[(selected["store"] == store_filter) | (selected["store"] == "ALL")]
    if not selected.empty:
        st.plotly_chart(
            px.line(selected, x="ds", y="forecast", color="node", markers=True,
                    title=f"{level} forecasts"),
            use_container_width=True,
        )
    st.subheader("Reconciliation validation")
    if reconciliation.empty:
        st.warning("No reconciliation validation results are available.")
    else:
        st.dataframe(reconciliation, use_container_width=True)
        check_columns = [
            column for column in reconciliation.columns if column.startswith("company_equals")
        ]
        valid = bool(check_columns) and reconciliation[check_columns].fillna(False).all().all()
        if valid:
            st.success("All reconciliation checks passed.")
        else:
            st.error("Reconciliation failed: at least one parent/child check is false.")

elif page == "Model Comparison":
    if leaderboard.empty:
        st.warning("No model leaderboard is available.")
    else:
        st.subheader("Leaderboard")
        st.dataframe(leaderboard, use_container_width=True)
        chart_columns = [column for column in ("mae", "rmse", "wape") if column in leaderboard]
        if chart_columns:
            st.plotly_chart(
                px.bar(leaderboard, x="model", y=chart_columns, barmode="group",
                       title="Rolling-origin model comparison"),
                use_container_width=True,
            )
        if not metrics.empty and "selected_model" in metrics:
            st.info(f"Selected model: **{metrics.iloc[0]['selected_model']}**.")

elif page == "Drift Monitoring":
    st.subheader("Data drift")
    if drift:
        c1, c2, c3 = st.columns(3)
        c1.metric("PSI", f"{float(drift.get('psi', 0.0)):.4f}")
        c2.metric("KS statistic", f"{float(drift.get('ks_statistic', 0.0)):.4f}")
        c3.metric("KS p-value", f"{float(drift.get('ks_p_value', 0.0)):.6f}")
        st.code(str(drift.get("status", "UNAVAILABLE")))
    warning_threshold = st.slider("PSI warning threshold", 0.01, 0.50, 0.10)
    critical_threshold = st.slider("PSI critical threshold", 0.05, 1.00, 0.25)
    if critical_threshold < warning_threshold:
        st.warning("Critical threshold should be greater than or equal to warning threshold.")
    if not feature_drift.empty:
        st.plotly_chart(
            px.bar(feature_drift, x="feature", y="psi", color="severity",
                   title="Feature-level PSI"),
            use_container_width=True,
        )
        st.dataframe(feature_drift, use_container_width=True)
    if not drift_history.empty and "run_timestamp" in drift_history and "psi" in drift_history:
        st.subheader("Historical drift trend")
        st.plotly_chart(
            px.line(drift_history, x="run_timestamp", y="psi", color="feature",
                    markers=True, title="Feature PSI history"),
            use_container_width=True,
        )
    st.subheader("Forecast performance degradation")
    if not performance.empty:
        chart_columns = [column for column in ("mae", "rmse", "wape") if column in performance]
        if chart_columns:
            st.line_chart(performance.set_index("target_date")[chart_columns])
        st.dataframe(performance, use_container_width=True)
    else:
        st.info("No matched actual demand is available for forecast performance monitoring.")

else:
    st.subheader("Inventory planning")
    lead_time = st.slider("Lead time (days)", 0, 90, 7)
    service_level = st.slider("Service level", 0.50, 0.99, 0.95)
    on_hand = st.number_input("Default on-hand inventory", min_value=0.0, value=0.0, step=1.0)
    if inventory.empty:
        st.info("No inventory recommendations are available.")
    elif "level" not in hierarchy:
        st.warning("Hierarchy data is unavailable.")
    else:
        try:
            inventory_recalc = calculate_inventory(
                hierarchy,
                lead_time_days=lead_time,
                service_level=service_level,
                on_hand=on_hand,
            )
            if region_filter != "All":
                inventory_recalc = inventory_recalc[
                    inventory_recalc["region"] == region_filter
                ]
            if store_filter != "All":
                inventory_recalc = inventory_recalc[
                    inventory_recalc["store"] == store_filter
                ]
            if sku_filter != "All":
                inventory_recalc = inventory_recalc[
                    inventory_recalc["sku"] == sku_filter
                ]
            if inventory_recalc.empty:
                st.info("No inventory recommendations match the selected filters.")
            else:
                st.plotly_chart(
                    px.bar(inventory_recalc, x="sku", y=["reorder_point", "recommended_replenishment"],
                           barmode="group", color="store",
                           title="Reorder and replenishment quantities"),
                    use_container_width=True,
                )
                st.plotly_chart(
                    px.bar(inventory_recalc, x="sku", y="stockout_risk",
                           color="store", title="Stockout risk"),
                    use_container_width=True,
                )
                st.dataframe(inventory_recalc, use_container_width=True)
        except Exception as exc:
            st.error(f"Inventory calculation unavailable: {exc}")
    if not performance_alerts.empty:
        st.subheader("Forecast performance alerts")
        st.dataframe(performance_alerts, use_container_width=True)
