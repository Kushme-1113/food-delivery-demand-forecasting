"""Interactive Streamlit Dashboard for Food Delivery Demand Forecasting & Operations."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import sys
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.models import compute_resource_scenarios

PROCESSED_DIR = BASE_DIR / "data" / "processed"
EVIDENCE_PATH = BASE_DIR / "evidence.json"

st.set_page_config(
    page_title="Food Delivery Demand Forecasting & Ops",
    page_icon="📦",
    layout="wide",
)

st.title("Food Delivery Demand Forecasting & Operations Analytics")
st.caption(
    "Data Source: Genpact / Analytics Vidhya Food Demand Forecasting (Weeks 1–145) | "
    "Holdout Test Period: Weeks 131–145"
)

if not EVIDENCE_PATH.exists():
    st.error("Pipeline artifacts not found. Run `python3 -m src.pipeline` first.")
    st.stop()

with open(EVIDENCE_PATH, encoding="utf-8") as f:
    evidence = json.load(f)

preds_df = pd.read_csv(PROCESSED_DIR / "test_predictions.csv")
model_comp_df = pd.read_csv(PROCESSED_DIR / "model_comparison.csv")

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
c1.metric("Best Forecasting Model", evidence["best_model"])
c2.metric("Test Observations", f"{len(filtered):,}")
c3.metric("Actual Test Orders", f"{int(filtered['num_orders'].sum()):,}")
c4.metric("Predicted Test Orders", f"{int(filtered['predicted_orders'].sum()):,}")

tab1, tab2, tab3 = st.tabs(
    ["Forecast vs Actuals", "Model Benchmark & Drivers", "Resource Planning Scenarios"]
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
        )
        fig_cat = px.bar(cat_agg, x="category", y=["num_orders", "predicted_orders"], barmode="group")
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_b:
        st.subheader("Top 10 Fulfillment Centers (Filtered)")
        ctr_agg = (
            filtered.groupby("center_id")[["num_orders", "predicted_orders"]]
            .sum()
            .sort_values("num_orders", ascending=False)
            .head(10)
            .reset_index()
        )
        ctr_agg["center_id"] = ctr_agg["center_id"].astype(str)
        fig_ctr = px.bar(ctr_agg, x="center_id", y=["num_orders", "predicted_orders"], barmode="group")
        st.plotly_chart(fig_ctr, use_container_width=True)

with tab2:
    st.subheader("Chronological Holdout Model Comparison")
    st.dataframe(model_comp_df, use_container_width=True)

    st.subheader("Top Predictive Features")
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
    st.subheader("Rider & Kitchen Capacity Scenario Planner (Week 145 Forecast)")
    st.info(
        "Operational planning scenarios translate forecasted weekly orders into rider shift "
        "requirements using explicit, configurable assumptions (not observed rider logs)."
    )
    col_s1, col_s2 = st.columns(2)
    orders_per_shift = col_s1.slider("Orders per Rider Shift (Weekly)", 15, 60, 30, 5)
    safety_buffer = col_s2.slider("Peak Safety Buffer (%)", 0, 40, 15, 5)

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

    k1, k2, k3 = st.columns(3)
    k1.metric("Forecasted Orders (Latest Week)", f"{int(scenarios['predicted_orders'].sum()):,}")
    k2.metric("Base Rider Shifts Required", f"{int(scenarios['base_rider_shifts'].sum()):,}")
    k3.metric(
        f"Buffered Rider Shifts (+{safety_buffer}%)",
        f"{int(scenarios['buffered_rider_shifts'].sum()):,}",
    )
    st.dataframe(scenarios.head(20), use_container_width=True)
