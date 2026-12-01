# Food Delivery Demand Forecasting & Operations Analytics

**Live Demo:** https://food-delivery-demand-forecasting-3unfftxyx4nujebcdxgwgm.streamlit.app/ *(Public Synthetic Demo Mode — full 456,548-row offline benchmark results preserved in `evidence.json`)*

An end-to-end time-series forecasting, SQL analytics, and rider capacity planning system built on 456,548 weekly meal-center demand records.

## 1. Business Problem
Food-delivery fulfillment centers face high operational waste when rider shifts and kitchen inventory are misallocated—under-forecasting causes SLA breaches and late deliveries, while over-forecasting inflates idle rider cost and perishable food spoilage.

## 2. Project Objective
Build a leakage-free, chronologically validated forecasting pipeline to predict weekly meal demand across fulfillment centers, quantify promotional lift via SQL, and translate forecasts into configurable rider-shift capacity scenarios.

## 3. Dataset and Source
- **Source:** Genpact / Analytics Vidhya Food Demand Forecasting Challenge (`train.csv`, `meal_info.csv`, `fulfilment_center_info.csv`).
- **Scale:** 456,548 observations across 145 weeks, 77 fulfillment centers, 51 meals, 51 cities, and 8 regions.
- See [DATASET.md](DATASET.md) for schema, quality checks, and limitations.

## 4. Technical Methodology
1. **Data Quality & SQL Layer:** Validated 0 missing keys, built a normalized SQLite database (`food_demand.db`), and executed 5 analytical SQL queries (`sql/analytics_queries.sql`).
2. **Causal Feature Engineering:** Engineered 55 features including lag orders (`1, 2, 3, 4, 8, 12` weeks), shifted rolling means/stds (`4, 8, 12` weeks), discount metrics, promotional interaction flags, cyclical week encodings, and train-only smoothed target encodings.
3. **Chronological Validation:** Split strictly by time—Train (Weeks 1–115: 358,073 rows), Validation (Weeks 116–130: 49,170 rows), Holdout Test (Weeks 131–145: 49,305 rows).
4. **Modeling:** Compared Naive Lag-1 and 4-Week Moving Average baselines against Ridge Regression, Random Forest, XGBoost, and LightGBM trained on `log1p(num_orders)`.

## 5. Architecture
```mermaid
flowchart LR
    A[Raw CSVs] --> B[Data Cleaning & SQLite DB]
    B --> C[SQL Analytics Queries]
    B --> D[Causal Lag & Rolling Features]
    D --> E[Chronological Split W1-115 / W116-130 / W131-145]
    E --> F[Baselines + RF + XGBoost + LightGBM]
    F --> G[Holdout Evaluation & Error Analysis]
    G --> H[Streamlit Ops & Rider Capacity Dashboard]
```

## 6. Model Evaluation (Holdout Test: Weeks 131–145)
> **Forecasting Scenario Disclosure:** The primary comparison below evaluates **1-step-ahead rolling-origin forecasting** (using actual observed prior-week demand lags). We also evaluated **strict 15-week recursive multi-step forecasting** (using predicted orders after Week 130 with zero future actuals), where XGBoost achieved **MAE = 78.91**, **RMSE = 178.56**, **RMSLE = 0.5238**, and **R² = 0.7400**.

| Model | Test MAE | Test RMSE | Test RMSLE | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (1-Step-Ahead, Selected on Val RMSE)** | **67.64** | **163.26** | **0.4796** | **0.7827** |
| **XGBoost (15-Week Recursive Multi-Step)** | **78.91** | **178.56** | **0.5238** | **0.7400** |
| LightGBM | 68.31 | 167.18 | 0.4803 | 0.7721 |
| Random Forest | 68.08 | 160.66 | 0.4893 | 0.7895 |
| 4-Week Moving Avg Baseline | 98.63 | 259.25 | 0.6448 | 0.4520 |
| Naive Baseline (Lag-1) | 96.98 | 262.93 | 0.6954 | 0.4363 |

## 7. Key Findings
- **30.3% MAE & 37.9% RMSE Reduction:** XGBoost reduced holdout MAE from `96.98` (Naive Lag-1) to `67.64`.
- **Promotional Multiplier:** Combined emailer + homepage promotions averaged `816.25` weekly orders per center-meal pair vs `211.42` without promotions (3.86×).
- **Resource Planning (Week 145):** Forecasted `682,718.94` total orders; under an explicit assumption of 30 orders/rider shift and 15% safety buffer, centers require `22,796` base shifts (`26,215` buffered shifts).

## 8. Dashboard & Charts
![Streamlit Operations Dashboard](charts/06_dashboard_preview.png)

- `charts/06_dashboard_preview.png` — Live Streamlit Operations & Rider Capacity Dashboard
- `charts/01_weekly_demand_trend.png` — Weekly demand & chronological split boundaries
- `charts/02_category_cuisine_heatmap.png` — Category × Cuisine demand heatmap
- `charts/03_model_comparison_rmse.png` — Holdout test RMSE across models
- `charts/04_forecast_vs_actual_weekly.png` — Aggregate weekly actual vs predicted orders
- `charts/05_feature_importance.png` — Top 15 predictive features

## 9. Installation Instructions
```bash
pip install -r requirements.txt
python3 -m src.pipeline
pytest -v
streamlit run app/dashboard.py
```

## 10. Limitations
- Weekly granularity prevents hourly peak-shift (lunch vs dinner) forecasting.
- Anonymized `city_code` and `week` indices prevent joining external weather or holiday calendars.
- Rider shift scenarios rely on configurable capacity assumptions rather than observed rider GPS logs.

## 11. Future Improvements
- Incorporate hierarchical reconciliation (bottom-up center-to-region reconciliation).
- Add quantile regression (`alpha = 0.1, 0.5, 0.9`) for probabilistic safety-stock intervals.
