"""Leakage-free time-series feature engineering and chronological splitting."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

LAG_WEEKS = [1, 2, 3, 4, 8, 12]
ROLLING_WINDOWS = [4, 8, 12]

CAT_COLS = ["category", "cuisine", "center_type"]
ID_COLS = ["center_id", "meal_id", "city_code", "region_code"]


def engineer_time_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly causal lag, rolling, price, promo, and cyclical features.

    All lag and rolling features are computed using strictly past weeks (shift >= 1)
    within each (center_id, meal_id) series to prevent target leakage.
    """
    out = df.sort_values(["center_id", "meal_id", "week"]).copy()
    grp = out.groupby(["center_id", "meal_id"], sort=False)["num_orders"]

    for lag in LAG_WEEKS:
        out[f"orders_lag_{lag}"] = grp.shift(lag)

    shifted = grp.shift(1)
    for w in ROLLING_WINDOWS:
        out[f"rolling_mean_{w}"] = shifted.groupby(
            [out["center_id"], out["meal_id"]], sort=False
        ).transform(lambda s: s.rolling(window=w, min_periods=1).mean())
        out[f"rolling_std_{w}"] = shifted.groupby(
            [out["center_id"], out["meal_id"]], sort=False
        ).transform(lambda s: s.rolling(window=w, min_periods=2).std())

    out["has_lag_1"] = out["orders_lag_1"].notna().astype(int)
    out["lag_1_to_4_ratio"] = np.where(
        out["rolling_mean_4"] > 0,
        out["orders_lag_1"].fillna(0) / (out["rolling_mean_4"] + 1e-5),
        1.0,
    )

    # Known-at-forecast-time price and promotional features
    out["discount_amount"] = out["base_price"] - out["checkout_price"]
    out["discount_pct"] = (out["discount_amount"] / out["base_price"].replace(0, np.nan)).fillna(0.0)
    out["promo_combo"] = out["emailer_for_promotion"] * out["homepage_featured"]
    out["any_promo"] = ((out["emailer_for_promotion"] == 1) | (out["homepage_featured"] == 1)).astype(int)

    # Cyclical seasonality proxy (52-week annual cycle and 4-week monthly cycle)
    out["week_sin_52"] = np.sin(2 * np.pi * (out["week"] % 52) / 52.0)
    out["week_cos_52"] = np.cos(2 * np.pi * (out["week"] % 52) / 52.0)
    out["week_sin_4"] = np.sin(2 * np.pi * (out["week"] % 4) / 4.0)
    out["week_cos_4"] = np.cos(2 * np.pi * (out["week"] % 4) / 4.0)

    return out


def chronological_split(
    df: pd.DataFrame, train_end_week: int = 115, val_end_week: int = 130
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically into train, validation, and test sets."""
    train_df = df[df["week"] <= train_end_week].copy()
    val_df = df[(df["week"] > train_end_week) & (df["week"] <= val_end_week)].copy()
    test_df = df[df["week"] > val_end_week].copy()
    return train_df, val_df, test_df


def fit_apply_train_encodings(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Fit smoothed target encodings and fill values strictly on train_df."""
    global_mean = float(train_df["num_orders"].mean())
    smoothing = 10.0

    encoded_cols: List[str] = []
    dfs = [train_df.copy(), val_df.copy(), test_df.copy()]

    for col in CAT_COLS + ID_COLS:
        stats = train_df.groupby(col)["num_orders"].agg(["count", "mean"])
        smooth_map = (
            (stats["count"] * stats["mean"] + smoothing * global_mean)
            / (stats["count"] + smoothing)
        ).to_dict()
        enc_name = f"{col}_te"
        encoded_cols.append(enc_name)
        for d in dfs:
            d[enc_name] = d[col].map(smooth_map).fillna(global_mean)

    # One-hot encode low-cardinality category/cuisine/center_type strictly from train_df
    train_dummies = pd.get_dummies(dfs[0][CAT_COLS], drop_first=False, dtype=float)
    dummy_cols = list(train_dummies.columns)
    for idx in range(3):
        part = pd.get_dummies(dfs[idx][CAT_COLS], drop_first=False, dtype=float).reindex(
            columns=dummy_cols, fill_value=0.0
        )
        for c in dummy_cols:
            dfs[idx][c] = part[c].values

    numeric_features = (
        [f"orders_lag_{l}" for l in LAG_WEEKS]
        + [f"rolling_mean_{w}" for w in ROLLING_WINDOWS]
        + [f"rolling_std_{w}" for w in ROLLING_WINDOWS]
        + [
            "has_lag_1",
            "lag_1_to_4_ratio",
            "checkout_price",
            "base_price",
            "discount_amount",
            "discount_pct",
            "emailer_for_promotion",
            "homepage_featured",
            "promo_combo",
            "any_promo",
            "op_area",
            "week_sin_52",
            "week_cos_52",
            "week_sin_4",
            "week_cos_4",
        ]
        + encoded_cols
        + dummy_cols
    )

    # Impute missing lag/rolling values using 0 for lags and train median for rolling std
    for d in dfs:
        for l in LAG_WEEKS:
            d[f"orders_lag_{l}"] = d[f"orders_lag_{l}"].fillna(0.0)
        for w in ROLLING_WINDOWS:
            d[f"rolling_mean_{w}"] = d[f"rolling_mean_{w}"].fillna(0.0)
            d[f"rolling_std_{w}"] = d[f"rolling_std_{w}"].fillna(0.0)

    return dfs[0], dfs[1], dfs[2], numeric_features
