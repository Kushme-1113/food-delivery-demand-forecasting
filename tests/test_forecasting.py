"""Automated tests for Food Delivery Demand Forecasting pipeline."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.database import build_sqlite_db, run_analytical_queries
from src.features import (
    chronological_split,
    engineer_time_series_features,
    fit_apply_train_encodings,
)
from src.models import compute_metrics, compute_resource_scenarios


def _sample_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    weeks = list(range(1, 21))
    rows = []
    idx = 1
    for cid in [10, 20]:
        for mid in [100, 200]:
            for w in weeks:
                rows.append(
                    {
                        "id": idx,
                        "week": w,
                        "center_id": cid,
                        "meal_id": mid,
                        "checkout_price": 200.0 if w % 3 != 0 else 160.0,
                        "base_price": 200.0,
                        "emailer_for_promotion": 1 if w % 4 == 0 else 0,
                        "homepage_featured": 1 if w % 5 == 0 else 0,
                        "num_orders": 50 + w * 2 + (10 if cid == 10 else 0),
                    }
                )
                idx += 1
    train = pd.DataFrame(rows)
    meals = pd.DataFrame(
        [
            {"meal_id": 100, "category": "Beverages", "cuisine": "Indian"},
            {"meal_id": 200, "category": "Snacks", "cuisine": "Thai"},
        ]
    )
    centers = pd.DataFrame(
        [
            {"center_id": 10, "city_code": 501, "region_code": 56, "center_type": "TYPE_A", "op_area": 4.0},
            {"center_id": 20, "city_code": 502, "region_code": 77, "center_type": "TYPE_B", "op_area": 3.0},
        ]
    )
    return train, meals, centers


def test_no_target_leakage_in_lag_features():
    train, meals, centers = _sample_data()
    df = train.merge(meals, on="meal_id").merge(centers, on="center_id")
    feat = engineer_time_series_features(df)

    # Perturb num_orders at week 20 and verify week 20 features are unchanged
    df_perturbed = df.copy()
    df_perturbed.loc[df_perturbed["week"] == 20, "num_orders"] = 999999
    feat_perturbed = engineer_time_series_features(df_perturbed)

    w20_orig = feat[feat["week"] == 20].sort_values(["center_id", "meal_id"])
    w20_pert = feat_perturbed[feat_perturbed["week"] == 20].sort_values(["center_id", "meal_id"])

    lag_cols = [c for c in feat.columns if c.startswith("orders_lag_") or c.startswith("rolling_")]
    pd.testing.assert_frame_equal(w20_orig[lag_cols], w20_pert[lag_cols])


def test_chronological_split_ordering():
    train, meals, centers = _sample_data()
    df = train.merge(meals, on="meal_id").merge(centers, on="center_id")
    feat = engineer_time_series_features(df)
    tr, va, te = chronological_split(feat, train_end_week=12, val_end_week=16)

    assert tr["week"].max() <= 12
    assert va["week"].min() > 12 and va["week"].max() <= 16
    assert te["week"].min() > 16

    tr_e, va_e, te_e, fcols = fit_apply_train_encodings(tr, va, te)
    assert len(fcols) > 10
    assert not tr_e[fcols].isna().any().any()
    assert not va_e[fcols].isna().any().any()
    assert not te_e[fcols].isna().any().any()


def test_sqlite_db_and_queries(tmp_path):
    train, meals, centers = _sample_data()
    db_path = tmp_path / "test.db"
    build_sqlite_db(train, meals, centers, db_path=db_path)
    results = run_analytical_queries(db_path=db_path)
    assert "weekly_demand_summary" in results
    assert len(results["weekly_demand_summary"]) == 20
    assert "promotion_lift_analysis" in results


def test_metrics_and_resource_scenarios():
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 190.0, 300.0])
    m = compute_metrics(y_true, y_pred)
    assert m["MAE"] == pytest.approx(6.67, abs=0.05)
    assert m["R2"] > 0.9

    df = pd.DataFrame({"center_id": [1, 2], "predicted_orders": [300.0, 150.0]})
    sc = compute_resource_scenarios(df, orders_per_rider_shift=30.0, safety_buffer_pct=20.0)
    assert list(sc["base_rider_shifts"]) == [10, 5]
    assert list(sc["buffered_rider_shifts"]) == [12, 6]
