# Dataset Documentation — Food Delivery Demand Forecasting

## Source & Provenance
- **Dataset:** Food Demand Forecasting Challenge (originally released by Genpact via Analytics Vidhya).
- **Files:** `train.csv` (456,548 rows), `meal_info.csv` (51 meals), `fulfilment_center_info.csv` (77 centers).
- **Mirror Used:** Public GitHub archive (`Shivansh-Commits/Food-Demand-Forecasting-DATA-SCIENCE-CHALLANGE`), reproducible via `src/data_loader.py`.
- **Usage Note:** Public benchmark dataset used strictly for educational portfolio and non-commercial research. Does **not** represent Swiggy internal production data.

## Schema & Quality Inspection
- **Time Span:** 145 anonymized weeks (`week` 1 to 145).
- **Missing Values:** 0 missing values across all columns in `train.csv`, `meal_info.csv`, and `fulfilment_center_info.csv`.
- **Duplicates:** 0 duplicate `id` values; 0 duplicate `(week, center_id, meal_id)` keys.
- **Target (`num_orders`):** Min = 13, Median = 136, Mean = 261.87, Max = 24,299 (right-skewed positive counts).
- **Price Anomaly:** `checkout_price > base_price` occurs in 116,101 rows (25.4%), likely reflecting delivery/surge surcharges or base-price list updates; preserved cleanly via `discount_amount = base_price - checkout_price`.

## Key Limitations
1. **Weekly Granularity:** No daily or hourly timestamps, preventing intra-day lunch/dinner peak modeling.
2. **Anonymized Geography & Calendar:** `city_code`, `region_code`, and `week` numbers lack real-world dates/coordinates, preventing external weather or holiday joins.
3. **Sparse Center-Meal History:** Not every `(center_id, meal_id)` pair is active in all 145 weeks, creating cold-start lags handled via `has_lag_1` indicators.
