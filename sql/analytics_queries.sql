-- 1. Weekly Total Demand and Revenue Proxy
-- name: weekly_demand_summary
SELECT
    week,
    COUNT(*) AS active_center_meal_pairs,
    SUM(num_orders) AS total_orders,
    ROUND(AVG(num_orders), 2) AS avg_orders_per_pair,
    ROUND(SUM(checkout_price * num_orders), 2) AS gross_revenue_proxy
FROM orders
GROUP BY week
ORDER BY week;

-- 2. Top 15 Fulfillment Centers by Total Orders
-- name: top_centers_by_demand
SELECT
    c.center_id,
    c.city_code,
    c.region_code,
    c.center_type,
    c.op_area,
    SUM(o.num_orders) AS total_orders,
    ROUND(AVG(o.num_orders), 2) AS avg_weekly_orders_per_meal,
    COUNT(DISTINCT o.meal_id) AS distinct_meals_served
FROM orders o
JOIN centers c ON o.center_id = c.center_id
GROUP BY c.center_id, c.city_code, c.region_code, c.center_type, c.op_area
ORDER BY total_orders DESC
LIMIT 15;

-- 3. Demand by Meal Category and Cuisine
-- name: category_cuisine_performance
SELECT
    m.category,
    m.cuisine,
    COUNT(*) AS observations,
    SUM(o.num_orders) AS total_orders,
    ROUND(AVG(o.num_orders), 2) AS avg_orders,
    ROUND(AVG(o.checkout_price), 2) AS avg_checkout_price,
    ROUND(AVG((o.base_price - o.checkout_price) / NULLIF(o.base_price, 0)) * 100, 2) AS avg_discount_pct
FROM orders o
JOIN meals m ON o.meal_id = m.meal_id
GROUP BY m.category, m.cuisine
ORDER BY total_orders DESC;

-- 4. Promotional Lift Analysis (Emailer & Homepage Feature)
-- name: promotion_lift_analysis
SELECT
    emailer_for_promotion,
    homepage_featured,
    COUNT(*) AS observations,
    SUM(num_orders) AS total_orders,
    ROUND(AVG(num_orders), 2) AS avg_orders,
    ROUND(AVG(checkout_price), 2) AS avg_checkout_price
FROM orders
GROUP BY emailer_for_promotion, homepage_featured
ORDER BY avg_orders DESC;

-- 5. Demand by Center Type and Region
-- name: region_center_type_summary
SELECT
    c.region_code,
    c.center_type,
    COUNT(DISTINCT c.center_id) AS num_centers,
    SUM(o.num_orders) AS total_orders,
    ROUND(AVG(o.num_orders), 2) AS avg_orders_per_record
FROM orders o
JOIN centers c ON o.center_id = c.center_id
GROUP BY c.region_code, c.center_type
ORDER BY total_orders DESC;
