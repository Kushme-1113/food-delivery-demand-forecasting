"""Interactive Streamlit Dashboard for Food Delivery Demand Forecasting & Operations."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.models import compute_resource_scenarios

PROCESSED_PATH = BASE_DIR / "data" / "processed" / "test_predictions.csv"
MODEL_COMP_PATH = BASE_DIR / "data" / "processed" / "model_comparison.csv"
DEMO_PATH = BASE_DIR / "demo_data" / "synthetic_demand_demo.csv"
EVIDENCE_PATH = BASE_DIR / "evidence.json"

st.set_page_config(
    page_title="Food Delivery Demand Forecasting & Ops",
    page_icon="📦",
    layout="wide",
)

st.title("Food Delivery Demand Forecasting & Operations Analytics")

if not EVIDENCE_PATH.exists():
    st.error("`evidence.json` not found.")
    st.stop()

with open(EVIDENCE_PATH, encoding="utf-8") as f:
    evidence = json.load(f)

if PROCESSED_PATH.exists() and MODEL_COMP_PATH.exists():
    preds_df = pd.read_csv(PROCESSED_PATH)
    model_comp_df = pd.read_csv(MODEL_COMP_PATH)
    is_demo = False
    st.caption(
        "Full Local Benchmark Mode: Genpact / Analytics Vidhya Food Demand Forecasting "
        "(456,548 rows, Weeks 1–145 | Holdout Test: Weeks 131–145)."
    )
elif DEMO_PATH.exists():
    preds_df = pd.read_csv(DEMO_PATH)
    model_comp_df = pd.DataFrame(evidence["model_comparison"])
    is_demo = True
    st.info(
        "**Public Synthetic Demo Mode:** Because the full 456,548-row benchmark CSV lacks an "
        "open redistribution license, this hosted preview runs on a lightweight **synthetic** "
        "1,440-row dataset (`12` centers × `8` meals × `15` weeks). The **Model Benchmark & "
        "Drivers** tab displays the verified offline benchmark results recorded in `evidence.json`."
    )
else:
    st.error("Neither local pipeline outputs nor `demo_data/synthetic_demand_demo.csv` found.")
    st.stop()

# Sidebar filters
st.sidebar.header("Operational Filters")
selected_region = st.sidebar.multiselect(
    "Center Type",
    options=sorted(preds_df["center_type"].unique()),
    default=sorted(preds_df["center_type"].unique()),
)
selected_cuisine = st.sidebar.multiselect(
    "Cuisine",
    options=sorted(preds_df["cuisine"].unique()),
    default=sorted(preds_df["cuisine"].unique()),
)
selected_category = st.sidebar.multiselect(
    "Meal Category",
    options=sorted(preds_df["category"].unique()),
    default=sorted(preds_df["category"].unique()),
)

filtered = preds_df[
    preds_df["center_type"].isin(selected_region)
    & preds_df["cuisine"].isin(selected_cuisine)
    & preds_df["category"].isin(selected_category)
]

# KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Benchmark Best Model", evidence["best_model"])
c2.metric("Filtered Observations", f"{len(filtered):,}")
c3.metric("Actual Orders (Slice)", f"{int(filtered['num_orders'].sum()):,}")
c4.metric("Predicted Orders (Slice)", f"{int(filtered['predicted_orders'].sum()):,}")

tab1, tab2, tab3 = st.tabs(
    ["Forecast vs Actuals & Promos", "Model Benchmark & Drivers", "Resource Planning Scenarios"]
)

with tab1:
    st.subheader("Weekly Aggregate Demand: Actual vs Forecast (Weeks 131–145)")
    weekly = (
        filtered.groupby("week")[["num_orders", "predicted_orders"]].sum().reset_index()
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=weekly["week"],
            y=weekly["num_orders"],
            mode="lines+markers",
            name="Actual Orders",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=weekly["week"],
            y=weekly["predicted_orders"],
            mode="lines+markers",
            name="Predicted Orders",
            line=dict(dash="dash"),
        )
    )
    fig.update_layout(xaxis_title="Week", yaxis_title="Total Weekly Orders")
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Demand by Category")
        cat_agg = (
            filtered.groupby("category")[["num_orders", "predicted_orders"]]
            .sum()
            .sort_values("num_orders", ascending=False)
            .reset_index()
            .rename(columns={"num_orders": "Actual Orders", "predicted_orders": "Predicted Orders"})
        )
        fig_cat = px.bar(
            cat_agg,
            x="category",
            y=["Actual Orders", "Predicted Orders"],
            barmode="group",
            labels={"value": "Orders", "variable": "Series", "category": "Meal Category"},
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_b:
        st.subheader("Top 10 Fulfillment Centers (Filtered)")
        ctr_agg = (
            filtered.groupby("center_id")[["num_orders", "predicted_orders"]]
            .sum()
            .sort_values("num_orders", ascending=False)
            .head(10)
            .reset_index()
            .rename(columns={"num_orders": "Actual Orders", "predicted_orders": "Predicted Orders"})
        )
        ctr_agg["center_id"] = ctr_agg["center_id"].astype(str)
        fig_ctr = px.bar(
            ctr_agg,
            x="center_id",
            y=["Actual Orders", "Predicted Orders"],
            barmode="group",
            labels={"value": "Orders", "variable": "Series", "center_id": "Center ID"},
        )
        fig_ctr.update_xaxes(type="category")
        st.plotly_chart(fig_ctr, use_container_width=True)

    st.subheader("Promotional Lift Analysis (Emailer & Homepage Featured)")
    promo_agg = (
        filtered.groupby(["emailer_for_promotion", "homepage_featured"])["num_orders"]
        .mean()
        .round(2)
        .reset_index()
    )
    promo_agg["Promo Tier"] = promo_agg.apply(
        lambda r: (
            "Emailer + Homepage"
            if r["emailer_for_promotion"] == 1 and r["homepage_featured"] == 1
            else (
                "Homepage Only"
                if r["homepage_featured"] == 1
                else ("Emailer Only" if r["emailer_for_promotion"] == 1 else "No Promotion")
            )
        ),
        axis=1,
    )
    fig_promo = px.bar(
        promo_agg.sort_values("num_orders", ascending=False),
        x="Promo Tier",
        y="num_orders",
        labels={"num_orders": "Avg Orders / Center-Meal-Week"},
        title="Average Weekly Demand by Promotion Type (Filtered Slice)",
    )
    st.plotly_chart(fig_promo, use_container_width=True)

with tab2:
    st.subheader("Verified Offline Benchmark (Full 456,548-Row Dataset, Weeks 131–145)")
    st.caption(evidence.get("forecasting_scenario_disclosure", ""))
    st.dataframe(model_comp_df, use_container_width=True)

    rec = evidence.get("recursive_15week_test_metrics", {})
    if rec:
        st.info(
            f"**Strict 15-Week Recursive Multi-Step Forecast (XGBoost, zero future actuals after W130):** "
            f"MAE = `{rec['MAE']}`, RMSE = `{rec['RMSE']}`, RMSLE = `{rec['RMSLE']}`, R² = `{rec['R2']}`"
        )

    st.subheader("Top Predictive Features (XGBoost Benchmark)")
    top_f = pd.DataFrame(evidence["top_features"])
    if not top_f.empty:
        fig_f = px.bar(
            top_f.sort_values("importance", ascending=True),
            x="importance",
            y="feature",
            orientation="h",
        )
        st.plotly_chart(fig_f, use_container_width=True)

with tab3:
    st.subheader("Rider & Kitchen Capacity Scenario Planner (Latest Week Forecast)")
    st.info(
        "Operational planning scenarios translate forecasted weekly orders into rider shift "
        "requirements using explicit, configurable assumptions (not observed rider logs)."
    )
    col_s1, col_s2 = st.columns(2)
    orders_per_shift = col_s1.slider("Orders per Rider Shift (Weekly)", 15, 60, 30, 5)
    safety_buffer = col_s2.slider("Peak Safety Buffer (%)", 0, 40, 15, 5)

    if filtered.empty:
        st.warning("No rows match the selected filters.")
    else:
        w145 = (
            filtered[filtered["week"] == filtered["week"].max()]
            .groupby(["center_id", "city_code", "center_type"])["predicted_orders"]
            .sum()
            .reset_index()
        )
        scenarios = compute_resource_scenarios(
            w145,
            orders_per_rider_shift=float(orders_per_shift),
            safety_buffer_pct=float(safety_buffer),
        ).sort_values("buffered_rider_shifts", ascending=False)
        scenarios["predicted_orders"] = scenarios["predicted_orders"].round(1)
        scenarios["buffered_orders"] = scenarios["buffered_orders"].round(1)

        k1, k2, k3 = st.columns(3)
        k1.metric("Forecasted Orders (Latest Week)", f"{int(scenarios['predicted_orders'].sum()):,}")
        k2.metric("Base Rider Shifts Required", f"{int(scenarios['base_rider_shifts'].sum()):,}")
        k3.metric(
            f"Buffered Rider Shifts (+{safety_buffer}%)",
            f"{int(scenarios['buffered_rider_shifts'].sum()):,}",
        )
        st.dataframe(scenarios.head(20), use_container_width=True)
