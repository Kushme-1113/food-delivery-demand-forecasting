# Technical Report — Food Delivery Demand Forecasting & Operations Analytics

## 1. Executive Summary
This project implements an end-to-end demand forecasting and rider capacity planning pipeline on **456,548 weekly center-meal observations** across **77 fulfillment centers** and **51 meals** (Weeks 1–145). Using strictly causal time-series feature engineering and a chronological split (Train: Weeks 1–115, Validation: Weeks 116–130, Holdout Test: Weeks 131–145), **XGBoost** achieved **Test MAE = 67.64**, **Test RMSE = 163.26**, **Test RMSLE = 0.4796**, and **R² = 0.7827**—reducing Test MAE by **30.3%** and Test RMSE by **37.9%** relative to the Naive Lag-1 baseline (`MAE = 96.98`, `RMSE = 262.93`).

## 2. Leakage-Free Feature Engineering (55 Features)
- **Causal Lags:** `orders_lag_{1, 2, 3, 4, 8, 12}` computed within each `(center_id, meal_id)` series.
- **Shifted Rolling Statistics:** `rolling_mean_{4, 8, 12}` and `rolling_std_{4, 8, 12}` computed strictly on `shift(1)` so week *t* never observes week *t* demand.
- **Promotions & Pricing:** `checkout_price`, `base_price`, `discount_amount`, `discount_pct`, `emailer_for_promotion`, `homepage_featured`, `promo_combo`, `any_promo`.
- **Train-Only Target Encoding:** Smoothed target encoding for `center_id`, `meal_id`, `city_code`, `region_code`, `category`, `cuisine`, `center_type` fit exclusively on Weeks 1–115.

## 3. Holdout Test Evaluation (Weeks 131–145, n = 49,305)
| Model | Val MAE | Val RMSE | Test MAE | Test RMSE | Test RMSLE | Test sMAPE (%) | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **68.73** | **146.05** | **67.64** | **163.26** | **0.4796** | **35.78** | **0.7827** |
| LightGBM | 68.91 | 147.15 | 68.31 | 167.18 | 0.4803 | 35.86 | 0.7721 |
| Random Forest | 72.20 | 157.06 | 68.08 | 160.66 | 0.4893 | 36.34 | 0.7895 |
| 4-Week Moving Avg Baseline | 109.37 | 269.24 | 98.63 | 259.25 | 0.6448 | 44.58 | 0.4520 |
| Naive Baseline (Lag-1) | 105.63 | 252.80 | 96.98 | 262.93 | 0.6954 | 47.09 | 0.4363 |
| Ridge Regression | 116.99 | 524.23 | 113.88 | 651.24 | 0.6008 | 45.18 | -2.4582 |

*Observation on Ridge Regression:* Linear extrapolation in `log1p` space produced extreme predictions upon `expm1()` inversion on high-discount outliers, inflating RMSE (`651.24`). Tree ensembles naturally bound predictions within observed leaf ranges.

## 4. Operational Findings & Resource Planning (Week 145)
- **Promotional Synergy (SQL Analysis):** Records with neither promotion average `211.42` orders; emailer-only averages `431.28`; homepage-only averages `455.88`; both together average `816.25` orders (3.86× baseline).
- **Top Predictive Drivers:** `rolling_mean_12` (20.8%), `rolling_mean_8` (12.6%), `orders_lag_1` (11.4%), `any_promo` (11.0%), `emailer_for_promotion` (10.8%).
- **Simulated Rider Shift Scenario (Week 145):** Total predicted demand across 77 centers = `682,718.94` orders. Under explicit planning assumptions of **30 orders/rider shift** and a **15% peak safety buffer**, operations require **22,796 base shifts** and **26,215 buffered shifts**.
