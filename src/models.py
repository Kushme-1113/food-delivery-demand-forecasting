"""Forecasting baselines, ML models, evaluation metrics, error analysis, and resource planning."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute regression and forecasting accuracy metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred))))
    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(np.where(denom == 0, 0.0, 2.0 * np.abs(y_true - y_pred) / denom)) * 100.0)
    r2 = float(r2_score(y_true, y_pred))

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "RMSLE": round(rmsle, 4),
        "sMAPE_pct": round(smape, 2),
        "R2": round(r2, 4),
    }


def evaluate_baselines(
    val_df: pd.DataFrame, test_df: pd.DataFrame, train_median: float
) -> Tuple[List[Dict[str, object]], Dict[str, np.ndarray]]:
    """Evaluate Naive Lag-1 and 4-Week Moving Average baselines."""
    results = []
    test_preds = {}

    for name, col in [
        ("Naive Baseline (Lag-1)", "orders_lag_1"),
        ("4-Week Moving Avg Baseline", "rolling_mean_4"),
    ]:
        val_p = np.where(val_df[col].values > 0, val_df[col].values, train_median)
        test_p = np.where(test_df[col].values > 0, test_df[col].values, train_median)

        val_m = compute_metrics(val_df["num_orders"].values, val_p)
        test_m = compute_metrics(test_df["num_orders"].values, test_p)
        results.append(
            {
                "model": name,
                "val_MAE": val_m["MAE"],
                "val_RMSE": val_m["RMSE"],
                "val_RMSLE": val_m["RMSLE"],
                "test_MAE": test_m["MAE"],
                "test_RMSE": test_m["RMSE"],
                "test_RMSLE": test_m["RMSLE"],
                "test_sMAPE_pct": test_m["sMAPE_pct"],
                "test_R2": test_m["R2"],
            }
        )
        test_preds[name] = test_p

    return results, test_preds


def train_and_evaluate_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, np.ndarray], str]:
    """Train Ridge, Random Forest, XGBoost, and LightGBM on log1p(num_orders)."""
    X_train = train_df[feature_cols].values
    y_train_log = np.log1p(train_df["num_orders"].values)
    X_val = val_df[feature_cols].values
    y_val = val_df["num_orders"].values
    y_val_log = np.log1p(y_val)
    X_test = test_df[feature_cols].values
    y_test = test_df["num_orders"].values

    train_median = float(train_df["num_orders"].median())
    baseline_rows, test_preds = evaluate_baselines(val_df, test_df, train_median)

    models: Dict[str, object] = {}
    rows = list(baseline_rows)

    # 1. Ridge Regression
    ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
    ridge.fit(X_train, y_train_log)
    models["Ridge Regression"] = ridge

    # 2. Random Forest
    rf = RandomForestRegressor(
        n_estimators=120,
        max_depth=16,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=random_state,
    )
    rf.fit(X_train, y_train_log)
    models["Random Forest"] = rf

    # 3. XGBoost
    xgb_model = xgb.XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=30,
        eval_metric="rmse",
        n_jobs=-1,
        random_state=random_state,
    )
    xgb_model.fit(X_train, y_train_log, eval_set=[(X_val, y_val_log)], verbose=False)
    models["XGBoost"] = xgb_model

    # 4. LightGBM
    lgb_model = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=random_state,
        verbose=-1,
    )
    lgb_model.fit(
        X_train,
        y_train_log,
        eval_set=[(X_val, y_val_log)],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    models["LightGBM"] = lgb_model

    for name, model in models.items():
        val_p = np.clip(np.expm1(model.predict(X_val)), 0.0, None)
        test_p = np.clip(np.expm1(model.predict(X_test)), 0.0, None)
        val_m = compute_metrics(y_val, val_p)
        test_m = compute_metrics(y_test, test_p)
        rows.append(
            {
                "model": name,
                "val_MAE": val_m["MAE"],
                "val_RMSE": val_m["RMSE"],
                "val_RMSLE": val_m["RMSLE"],
                "test_MAE": test_m["MAE"],
                "test_RMSE": test_m["RMSE"],
                "test_RMSLE": test_m["RMSLE"],
                "test_sMAPE_pct": test_m["sMAPE_pct"],
                "test_R2": test_m["R2"],
            }
        )
        test_preds[name] = test_p

    results_df = pd.DataFrame(rows).sort_values("val_RMSE").reset_index(drop=True)
    # Select best ML model based on validation RMSE
    ml_only = results_df[results_df["model"].isin(models.keys())]
    best_model_name = str(ml_only.iloc[0]["model"])

    return results_df, models, test_preds, best_model_name


def extract_feature_importance(
    model: object, feature_cols: List[str], top_n: int = 15
) -> pd.DataFrame:
    """Extract normalized feature importances for tree-based models."""
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
        imp = imp / (imp.sum() + 1e-12)
        df = pd.DataFrame({"feature": feature_cols, "importance": imp})
        return df.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
    return pd.DataFrame(columns=["feature", "importance"])


def perform_error_analysis(
    test_df: pd.DataFrame, y_pred: np.ndarray
) -> Dict[str, pd.DataFrame]:
    """Analyze prediction residuals across category, cuisine, center_type, and volume."""
    err_df = test_df[["category", "cuisine", "center_type", "num_orders"]].copy()
    err_df["predicted_orders"] = np.clip(y_pred, 0.0, None)
    err_df["abs_error"] = np.abs(err_df["num_orders"] - err_df["predicted_orders"])
    err_df["sq_error"] = (err_df["num_orders"] - err_df["predicted_orders"]) ** 2
    err_df["bias"] = err_df["predicted_orders"] - err_df["num_orders"]

    summaries = {}
    for col in ["category", "cuisine", "center_type"]:
        grp = (
            err_df.groupby(col)
            .agg(
                count=("num_orders", "count"),
                mean_actual=("num_orders", "mean"),
                MAE=("abs_error", "mean"),
                RMSE=("sq_error", lambda s: float(np.sqrt(np.mean(s)))),
                mean_bias=("bias", "mean"),
            )
            .round(2)
            .sort_values("MAE", ascending=False)
            .reset_index()
        )
        summaries[col] = grp
    return summaries


def compute_resource_scenarios(
    center_forecasts: pd.DataFrame,
    orders_per_rider_shift: float = 30.0,
    safety_buffer_pct: float = 15.0,
) -> pd.DataFrame:
    """Translate center-level weekly demand forecasts into rider shift scenarios.

    Assumptions (explicitly parameterized, not observed rider logs):
    - Each rider shift handles `orders_per_rider_shift` weekly orders.
    - A `safety_buffer_pct` peak-hour buffer is applied to prevent SLA breaches.
    """
    out = center_forecasts.copy()
    out["base_rider_shifts"] = np.ceil(out["predicted_orders"] / orders_per_rider_shift).astype(int)
    out["buffered_orders"] = out["predicted_orders"] * (1.0 + safety_buffer_pct / 100.0)
    out["buffered_rider_shifts"] = np.ceil(
        out["buffered_orders"] / orders_per_rider_shift
    ).astype(int)
    out["buffer_extra_shifts"] = out["buffered_rider_shifts"] - out["base_rider_shifts"]
    return out


def evaluate_recursive_forecast(
    model: object,
    history_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    start_week: int = 131,
    end_week: int = 145,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Evaluate multi-step recursive forecasting without future actuals after start_week - 1."""
    recent_hist = history_df[history_df["week"] >= start_week - 12]
    series_map: Dict[Tuple[int, int], Dict[int, float]] = {}
    for row in recent_hist[["center_id", "meal_id", "week", "num_orders"]].itertuples(index=False):
        series_map.setdefault((int(row.center_id), int(row.meal_id)), {})[int(row.week)] = float(
            row.num_orders
        )

    preds_by_idx = np.zeros(len(test_df), dtype=float)
    test_reset = test_df.reset_index(drop=True)

    for w in range(start_week, end_week + 1):
        mask = test_reset["week"].values == w
        if not mask.any():
            continue
        w_df = test_reset.loc[mask].copy()
        keys = list(zip(w_df["center_id"].astype(int), w_df["meal_id"].astype(int)))

        for lag in [1, 2, 3, 4, 8, 12]:
            w_df[f"orders_lag_{lag}"] = [
                series_map.get(k, {}).get(w - lag, 0.0) for k in keys
            ]
        w_df["has_lag_1"] = [
            1 if (w - 1) in series_map.get(k, {}) else 0 for k in keys
        ]

        for win in [4, 8, 12]:
            means = []
            stds = []
            for k in keys:
                h = series_map.get(k, {})
                vals = [h[wk] for wk in range(w - win, w) if wk in h]
                means.append(float(np.mean(vals)) if vals else 0.0)
                stds.append(float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0)
            w_df[f"rolling_mean_{win}"] = means
            w_df[f"rolling_std_{win}"] = stds

        w_df["lag_1_to_4_ratio"] = np.where(
            w_df["rolling_mean_4"] > 0,
            w_df["orders_lag_1"] / (w_df["rolling_mean_4"] + 1e-5),
            1.0,
        )

        y_hat = np.clip(np.expm1(model.predict(w_df[feature_cols].values)), 0.0, None)
        preds_by_idx[mask] = y_hat

        for k, pred_val in zip(keys, y_hat):
            series_map.setdefault(k, {})[w] = float(pred_val)

    metrics = compute_metrics(test_reset["num_orders"].values, preds_by_idx)
    return metrics, preds_by_idx
