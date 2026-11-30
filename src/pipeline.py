"""End-to-end execution pipeline for Food Delivery Demand Forecasting."""

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_loader import (
    download_dataset,
    inspect_data_quality,
    load_raw_data,
    merge_and_clean,
)
from src.database import build_sqlite_db, run_analytical_queries
from src.features import (
    chronological_split,
    engineer_time_series_features,
    fit_apply_train_encodings,
)
from src.models import (
    compute_resource_scenarios,
    evaluate_recursive_forecast,
    extract_feature_importance,
    perform_error_analysis,
    train_and_evaluate_models,
)

BASE_DIR = Path(__file__).resolve().parent.parent
CHARTS_DIR = BASE_DIR / "charts"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


def generate_charts(
    df: pd.DataFrame,
    results_df: pd.DataFrame,
    test_df: pd.DataFrame,
    best_preds: np.ndarray,
    feat_imp: pd.DataFrame,
) -> None:
    """Generate and save EDA, model evaluation, and forecast charts."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Weekly Total Demand Trend
    weekly = df.groupby("week")["num_orders"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(weekly["week"], weekly["num_orders"], color="#1f77b4", linewidth=1.8)
    ax.axvline(115, color="#ff7f0e", linestyle="--", label="Train/Val Split (W115)")
    ax.axvline(130, color="#d62728", linestyle="--", label="Val/Test Split (W130)")
    ax.set_title("Weekly Total Food Delivery Orders (Weeks 1–145)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Total Orders")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_weekly_demand_trend.png", dpi=160)
    plt.close(fig)

    # 2. Category x Cuisine Average Orders Heatmap
    piv = df.pivot_table(
        index="category", columns="cuisine", values="num_orders", aggfunc="mean"
    ).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(piv, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax)
    ax.set_title("Average Weekly Orders per Center-Meal Pair by Category & Cuisine")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_category_cuisine_heatmap.png", dpi=160)
    plt.close(fig)

    # 3. Model Comparison (Test RMSE & MAE)
    plot_res = results_df.sort_values("test_RMSE", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=plot_res, x="test_RMSE", y="model", palette="viridis", ax=ax)
    ax.set_title("Model Comparison on Holdout Test Set (Weeks 131–145) — Test RMSE")
    ax.set_xlabel("Test RMSE (Lower is Better)")
    ax.set_ylabel("")
    for p in ax.patches:
        w = p.get_width()
        ax.text(w + 2, p.get_y() + p.get_height() / 2, f"{w:.1f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_model_comparison_rmse.png", dpi=160)
    plt.close(fig)

    # 4. Aggregate Weekly Forecast vs Actual on Test Set
    t_agg = test_df[["week", "num_orders"]].copy()
    t_agg["predicted_orders"] = best_preds
    w_agg = t_agg.groupby("week")[["num_orders", "predicted_orders"]].sum().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(w_agg["week"], w_agg["num_orders"], marker="o", label="Actual Orders", linewidth=2)
    ax.plot(
        w_agg["week"],
        w_agg["predicted_orders"],
        marker="s",
        linestyle="--",
        label="Predicted Orders (Best Model)",
        linewidth=2,
    )
    ax.set_title("Test Period Aggregate Weekly Demand: Actual vs Forecast (Weeks 131–145)")
    ax.set_xlabel("Week")
    ax.set_ylabel("Total Weekly Orders")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_forecast_vs_actual_weekly.png", dpi=160)
    plt.close(fig)

    # 5. Top 15 Feature Importances
    if not feat_imp.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.barplot(data=feat_imp, x="importance", y="feature", palette="mako", ax=ax)
        ax.set_title("Top 15 Feature Importances (Best Tree Model)")
        ax.set_xlabel("Normalized Importance")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "05_feature_importance.png", dpi=160)
        plt.close(fig)


def run_pipeline() -> dict:
    """Execute the full demand forecasting pipeline and save verified evidence."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    download_dataset()
    train_raw, meals_raw, centers_raw = load_raw_data()
    quality = inspect_data_quality(train_raw, meals_raw, centers_raw)

    db_path = build_sqlite_db(train_raw, meals_raw, centers_raw)
    sql_results = run_analytical_queries(db_path)

    df = merge_and_clean(train_raw, meals_raw, centers_raw)
    df_feat = engineer_time_series_features(df)

    train_df, val_df, test_df = chronological_split(df_feat, train_end_week=115, val_end_week=130)
    train_enc, val_enc, test_enc, feature_cols = fit_apply_train_encodings(
        train_df, val_df, test_df
    )

    results_df, models, test_preds, best_model_name = train_and_evaluate_models(
        train_enc, val_enc, test_enc, feature_cols
    )
    best_model = models[best_model_name]
    best_preds = test_preds[best_model_name]

    feat_imp = extract_feature_importance(best_model, feature_cols, top_n=15)
    error_summaries = perform_error_analysis(test_enc, best_preds)

    # Also evaluate strict 15-week recursive multi-step forecasting (no actuals after W130)
    history_df = pd.concat([train_enc, val_enc], ignore_index=True)
    recursive_metrics, _ = evaluate_recursive_forecast(
        best_model, history_df, test_enc, feature_cols, start_week=131, end_week=145
    )

    # Save artifacts for dashboard and reproducibility
    joblib.dump(
        {"model": best_model, "model_name": best_model_name, "feature_cols": feature_cols},
        MODELS_DIR / "best_model.joblib",
    )

    test_out = test_enc[
        ["id", "week", "center_id", "meal_id", "city_code", "region_code", "center_type", "category", "cuisine", "checkout_price", "base_price", "emailer_for_promotion", "homepage_featured", "num_orders"]
    ].copy()
    test_out["predicted_orders"] = np.round(best_preds, 2)
    test_out.to_csv(PROCESSED_DIR / "test_predictions.csv", index=False)
    results_df.to_csv(PROCESSED_DIR / "model_comparison.csv", index=False)

    # Resource planning scenario on latest test week (Week 145)
    w145 = (
        test_out[test_out["week"] == 145]
        .groupby(["center_id", "city_code", "center_type"])["predicted_orders"]
        .sum()
        .reset_index()
    )
    scenarios = compute_resource_scenarios(w145, orders_per_rider_shift=30.0, safety_buffer_pct=15.0)
    scenarios.to_csv(PROCESSED_DIR / "week145_resource_scenarios.csv", index=False)

    generate_charts(df, results_df, test_enc, best_preds, feat_imp)

    evidence = {
        "dataset": {
            "source": "Genpact / Analytics Vidhya Food Demand Forecasting Challenge",
            "quality": quality,
        },
        "splits": {
            "train_rows": int(len(train_enc)),
            "train_weeks": "1-115",
            "val_rows": int(len(val_enc)),
            "val_weeks": "116-130",
            "test_rows": int(len(test_enc)),
            "test_weeks": "131-145",
            "num_features": len(feature_cols),
        },
        "best_model": best_model_name,
        "forecasting_scenario_disclosure": (
            "Primary holdout evaluation (test_MAE/RMSE) uses 1-step-ahead rolling-origin forecasting "
            "with actual observed prior-week demand lags. Multi-step recursive 15-week forecasting "
            "(using predicted values after Week 130) is also reported separately."
        ),
        "recursive_15week_test_metrics": recursive_metrics,
        "model_comparison": results_df.to_dict(orient="records"),
        "top_features": feat_imp.head(10).to_dict(orient="records"),
        "error_by_center_type": error_summaries["center_type"].to_dict(orient="records"),
        "sql_promotion_lift": sql_results["promotion_lift_analysis"].to_dict(orient="records"),
        "week145_resource_summary": {
            "total_predicted_orders": round(float(scenarios["predicted_orders"].sum()), 2),
            "total_base_rider_shifts": int(scenarios["base_rider_shifts"].sum()),
            "total_buffered_rider_shifts_15pct": int(scenarios["buffered_rider_shifts"].sum()),
            "assumption_orders_per_rider_shift": 30.0,
            "assumption_safety_buffer_pct": 15.0,
        },
    }

    with open(BASE_DIR / "evidence.json", "w", encoding="utf-8") as f:
        json.dump(evidence, f, indent=2)

    return evidence


if __name__ == "__main__":
    ev = run_pipeline()
    print(f"Pipeline complete! Best model: {ev['best_model']}")
    print(pd.DataFrame(ev["model_comparison"]).to_string(index=False))
