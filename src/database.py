"""SQLite database builder and analytical query runner for Food Demand Forecasting."""

from pathlib import Path
import sqlite3
from typing import Dict
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "processed" / "food_demand.db"
DEFAULT_SQL_PATH = BASE_DIR / "sql" / "analytics_queries.sql"


def build_sqlite_db(
    train: pd.DataFrame,
    meals: pd.DataFrame,
    centers: pd.DataFrame,
    db_path: Path = DEFAULT_DB_PATH,
) -> Path:
    """Create SQLite database with normalized tables and indexes."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        centers.to_sql("centers", conn, if_exists="replace", index=False)
        meals.to_sql("meals", conn, if_exists="replace", index=False)
        train.to_sql("orders", conn, if_exists="replace", index=False)

        conn.execute("CREATE INDEX idx_orders_week ON orders(week);")
        conn.execute("CREATE INDEX idx_orders_center ON orders(center_id);")
        conn.execute("CREATE INDEX idx_orders_meal ON orders(meal_id);")
        conn.execute("CREATE INDEX idx_centers_city ON centers(city_code);")
        conn.commit()
    return db_path


def parse_named_queries(sql_path: Path = DEFAULT_SQL_PATH) -> Dict[str, str]:
    """Parse named SQL queries marked with '-- name: <query_name>'."""
    text = sql_path.read_text(encoding="utf-8")
    queries: Dict[str, str] = {}
    current_name = None
    buffer = []
    for line in text.splitlines():
        if line.strip().startswith("-- name:"):
            if current_name and buffer:
                queries[current_name] = "\n".join(buffer).strip()
                buffer = []
            current_name = line.split(":", 1)[1].strip()
        else:
            buffer.append(line)
    if current_name and buffer:
        queries[current_name] = "\n".join(buffer).strip()
    return queries


def run_analytical_queries(
    db_path: Path = DEFAULT_DB_PATH, sql_path: Path = DEFAULT_SQL_PATH
) -> Dict[str, pd.DataFrame]:
    """Execute all named analytical queries and return DataFrames."""
    queries = parse_named_queries(sql_path)
    results: Dict[str, pd.DataFrame] = {}
    with sqlite3.connect(db_path) as conn:
        for name, sql in queries.items():
            results[name] = pd.read_sql_query(sql, conn)
    return results
