"""Data loading, downloading, and quality inspection for Food Demand Forecasting."""

from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

DATASET_URLS = {
    "train.csv": "https://raw.githubusercontent.com/Shivansh-Commits/Food-Demand-Forecasting-DATA-SCIENCE-CHALLANGE/master/train.csv",
    "meal_info.csv": "https://raw.githubusercontent.com/Shivansh-Commits/Food-Demand-Forecasting-DATA-SCIENCE-CHALLANGE/master/meal_info.csv",
    "fulfilment_center_info.csv": "https://raw.githubusercontent.com/Shivansh-Commits/Food-Demand-Forecasting-DATA-SCIENCE-CHALLANGE/master/fulfilment_center_info.csv",
}


def download_dataset(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    """Download raw CSV files if not already present locally."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fname, url in DATASET_URLS.items():
        dest = raw_dir / fname
        if dest.exists() and not force:
            continue
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)


def load_raw_data(raw_dir: Path = RAW_DIR) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, meal_info, and fulfilment_center_info DataFrames."""
    train = pd.read_csv(raw_dir / "train.csv")
    meals = pd.read_csv(raw_dir / "meal_info.csv")
    centers = pd.read_csv(raw_dir / "fulfilment_center_info.csv")
    return train, meals, centers


def inspect_data_quality(
    train: pd.DataFrame, meals: pd.DataFrame, centers: pd.DataFrame
) -> Dict[str, object]:
    """Run data quality checks and return structured summary statistics."""
    merged = train.merge(meals, on="meal_id", how="left").merge(
        centers, on="center_id", how="left"
    )
    negative_discounts = int((merged["checkout_price"] > merged["base_price"]).sum())
    return {
        "train_rows": int(len(train)),
        "unique_weeks": int(train["week"].nunique()),
        "week_min": int(train["week"].min()),
        "week_max": int(train["week"].max()),
        "unique_centers": int(centers["center_id"].nunique()),
        "unique_meals": int(meals["meal_id"].nunique()),
        "unique_cities": int(centers["city_code"].nunique()),
        "unique_regions": int(centers["region_code"].nunique()),
        "missing_values_train": train.isna().sum().to_dict(),
        "duplicate_ids": int(train["id"].duplicated().sum()),
        "duplicate_week_center_meal": int(
            train.duplicated(subset=["week", "center_id", "meal_id"]).sum()
        ),
        "non_positive_orders": int((train["num_orders"] <= 0).sum()),
        "checkout_gt_base_count": negative_discounts,
        "unmatched_meals": int(merged["category"].isna().sum()),
        "unmatched_centers": int(merged["city_code"].isna().sum()),
        "num_orders_min": int(train["num_orders"].min()),
        "num_orders_median": float(train["num_orders"].median()),
        "num_orders_mean": float(train["num_orders"].mean()),
        "num_orders_max": int(train["num_orders"].max()),
    }


def merge_and_clean(
    train: pd.DataFrame, meals: pd.DataFrame, centers: pd.DataFrame
) -> pd.DataFrame:
    """Merge tables, sort chronologically, and add clean derived columns."""
    df = (
        train.merge(meals, on="meal_id", how="inner")
        .merge(centers, on="center_id", how="inner")
        .sort_values(["center_id", "meal_id", "week"])
        .reset_index(drop=True)
    )
    df["discount_amount"] = df["base_price"] - df["checkout_price"]
    df["discount_pct"] = (df["discount_amount"] / df["base_price"]).clip(lower=-1.0, upper=1.0)
    df["gross_revenue_proxy"] = df["checkout_price"] * df["num_orders"]
    return df
