-- ============================================================================
-- AICostIQ — 25 Analytical SQL Queries
-- Covers: KPIs, Trends, Model Efficiency, Budgets, ROI, CTEs, Window Functions
-- Tested against SQLite (data/aicostiq.db), with PostgreSQL equivalents noted.
-- ============================================================================

-- Q1. Total AI Spending, Requests, Tokens & Estimated Revenue
SELECT
    COUNT(*) AS total_requests,
    SUM(total_tokens) AS total_tokens,
    ROUND(SUM(total_cost), 4) AS total_ai_spending_usd,
    ROUND(SUM(estimated_revenue), 4) AS total_estimated_revenue_usd
FROM api_requests;

-- Q2. Monthly AI Spending & Request Volume
SELECT
    SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 7) AS fiscal_month,
    COUNT(*) AS total_requests,
    ROUND(SUM(total_cost), 4) AS monthly_spend_usd,
    ROUND(SUM(estimated_revenue), 4) AS monthly_revenue_usd
FROM api_requests
GROUP BY SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 7)
ORDER BY fiscal_month;

-- Q3. Daily API Usage & Spend
SELECT
    SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 10) AS request_date,
    COUNT(*) AS daily_requests,
    SUM(total_tokens) AS daily_tokens,
    ROUND(SUM(total_cost), 4) AS daily_cost_usd
FROM api_requests
GROUP BY SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 10)
ORDER BY request_date;

-- Q4. Department-Wise Expenditure
SELECT
    d.department_name,
    d.cost_center_code,
    COUNT(*) AS total_requests,
    ROUND(SUM(r.total_cost), 4) AS total_spend_usd
FROM api_requests r
JOIN departments d ON r.department_id = d.department_id
GROUP BY d.department_name, d.cost_center_code
ORDER BY total_spend_usd DESC;

-- Q5. Model-Wise Expenditure
SELECT
    m.model_name,
    p.provider_name,
    COUNT(*) AS total_requests,
    ROUND(SUM(r.total_cost), 4) AS total_spend_usd,
    ROUND(AVG(r.total_cost), 6) AS avg_cost_per_request_usd
FROM api_requests r
JOIN ai_models m ON r.model_id = m.model_id
JOIN ai_providers p ON r.provider_id = p.provider_id
GROUP BY m.model_name, p.provider_name
ORDER BY total_spend_usd DESC;

-- Q6. Provider-Wise Expenditure & Share of Total Spend (Window Function)
SELECT
    p.provider_name,
    COUNT(*) AS total_requests,
    ROUND(SUM(r.total_cost), 4) AS total_spend_usd,
    ROUND(100.0 * SUM(r.total_cost) / SUM(SUM(r.total_cost)) OVER (), 2) AS spend_share_pct
FROM api_requests r
JOIN ai_providers p ON r.provider_id = p.provider_id
GROUP BY p.provider_name
ORDER BY total_spend_usd DESC;

-- Q7. Most Frequently Used AI Model
SELECT
    m.model_name,
    p.provider_name,
    COUNT(*) AS request_count,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM api_requests), 2) AS usage_share_pct
FROM api_requests r
JOIN ai_models m ON r.model_id = m.model_id
JOIN ai_providers p ON r.provider_id = p.provider_id
GROUP BY m.model_name, p.provider_name
ORDER BY request_count DESC
LIMIT 5;

-- Q8. Highest Token-Consuming Users
SELECT
    r.user_id,
    d.department_name,
    u.team,
    COUNT(*) AS total_requests,
    SUM(r.total_tokens) AS total_tokens,
    ROUND(SUM(r.total_cost), 4) AS total_cost_usd
FROM api_requests r
JOIN users u ON r.user_id = u.user_id
JOIN departments d ON r.department_id = d.department_id
GROUP BY r.user_id, d.department_name, u.team
ORDER BY total_tokens DESC
LIMIT 10;

-- Q9. Average Response Time by Provider & Model
SELECT
    p.provider_name,
    m.model_name,
    ROUND(AVG(r.response_time_ms), 1) AS avg_response_time_ms,
    MIN(r.response_time_ms) AS min_response_time_ms,
    MAX(r.response_time_ms) AS max_response_time_ms
FROM api_requests r
JOIN ai_models m ON r.model_id = m.model_id
JOIN ai_providers p ON r.provider_id = p.provider_id
GROUP BY p.provider_name, m.model_name
ORDER BY avg_response_time_ms ASC;

-- Q10. Failed / Non-Successful API Requests Breakdown
SELECT
    status,
    COUNT(*) AS request_count,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM api_requests), 2) AS pct_of_total,
    ROUND(SUM(total_cost), 4) AS wasted_cost_usd
FROM api_requests
WHERE status <> 'success'
GROUP BY status
ORDER BY request_count DESC;

-- Q11. Monthly Token Consumption (Input vs. Output)
SELECT
    SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 7) AS fiscal_month,
    SUM(input_tokens) AS input_tokens,
    SUM(output_tokens) AS output_tokens,
    SUM(total_tokens) AS total_tokens
FROM api_requests
GROUP BY SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 7)
ORDER BY fiscal_month;

-- Q12. Cost per 1,000 Tokens by Model
SELECT
    m.model_name,
    SUM(r.total_tokens) AS total_tokens,
    ROUND(SUM(r.total_cost), 4) AS total_cost_usd,
    ROUND(
        CASE WHEN SUM(r.total_tokens) > 0
             THEN (SUM(r.total_cost) * 1000.0) / SUM(r.total_tokens)
             ELSE 0 END,
        6
    ) AS cost_per_1k_tokens_usd
FROM api_requests r
JOIN ai_models m ON r.model_id = m.model_id
GROUP BY m.model_name
ORDER BY cost_per_1k_tokens_usd DESC;

-- Q13. Highest-Cost Individual API Requests
SELECT
    r.request_id,
    r.timestamp,
    d.department_name,
    r.user_id,
    m.model_name,
    r.total_tokens,
    r.total_cost,
    r.business_value,
    r.estimated_revenue
FROM api_requests r
JOIN departments d ON r.department_id = d.department_id
JOIN ai_models m ON r.model_id = m.model_id
ORDER BY r.total_cost DESC
LIMIT 15;

-- Q14. Monthly Budget Utilization & Overrun Status (CTE + CASE)
WITH monthly_dept_spend AS (
    SELECT
        r.department_id,
        SUBSTR(CAST(r.timestamp AS VARCHAR(32)), 1, 7) AS fiscal_month,
        ROUND(SUM(r.total_cost), 4) AS actual_spend_usd
    FROM api_requests r
    GROUP BY r.department_id, SUBSTR(CAST(r.timestamp AS VARCHAR(32)), 1, 7)
)
SELECT
    m.fiscal_month,
    d.department_name,
    m.actual_spend_usd,
    b.monthly_budget_usd,
    ROUND((m.actual_spend_usd / b.monthly_budget_usd) * 100.0, 1) AS utilization_pct,
    CASE
        WHEN m.actual_spend_usd > b.monthly_budget_usd THEN 'Over Budget'
        WHEN (m.actual_spend_usd / b.monthly_budget_usd) * 100.0 >= b.alert_threshold_pct THEN 'Near Limit'
        ELSE 'Healthy'
    END AS budget_status
FROM monthly_dept_spend m
JOIN budgets b ON m.department_id = b.department_id AND m.fiscal_month = b.fiscal_month
JOIN departments d ON m.department_id = d.department_id
ORDER BY utilization_pct DESC;

-- Q15. Department Spending Comparison vs. Enterprise Average (Subquery + Window)
SELECT
    d.department_name,
    ROUND(SUM(r.total_cost), 4) AS dept_spend_usd,
    ROUND((SELECT SUM(total_cost) / 7.0 FROM api_requests), 4) AS avg_dept_spend_usd,
    RANK() OVER (ORDER BY SUM(r.total_cost) DESC) AS spend_rank
FROM api_requests r
JOIN departments d ON r.department_id = d.department_id
GROUP BY d.department_name
ORDER BY spend_rank;

-- Q16. Weekday vs. Weekend Usage Comparison
-- Note: For PostgreSQL, replace `CAST(strftime('%w', timestamp) AS INTEGER)` with `EXTRACT(DOW FROM timestamp)`.
SELECT
    CASE
        WHEN CAST(strftime('%w', timestamp) AS INTEGER) IN (0, 6) THEN 'Weekend'
        ELSE 'Weekday'
    END AS day_type,
    COUNT(*) AS total_requests,
    SUM(total_tokens) AS total_tokens,
    ROUND(SUM(total_cost), 4) AS total_cost_usd,
    ROUND(AVG(total_cost), 6) AS avg_cost_usd
FROM api_requests
GROUP BY day_type;

-- Q17. Revenue Generated by Departments
SELECT
    d.department_name,
    COUNT(*) AS total_requests,
    ROUND(SUM(r.estimated_revenue), 4) AS total_estimated_revenue_usd,
    ROUND(AVG(r.estimated_revenue), 4) AS avg_revenue_per_call_usd
FROM api_requests r
JOIN departments d ON r.department_id = d.department_id
GROUP BY d.department_name
ORDER BY total_estimated_revenue_usd DESC;

-- Q18. AI Model Efficiency (Success Rate, Latency & Cost per 1K Tokens)
SELECT
    m.model_name,
    p.provider_name,
    m.quality_score,
    COUNT(*) AS total_requests,
    ROUND(100.0 * SUM(CASE WHEN r.status = 'success' THEN 1 ELSE 0 END) / COUNT(*), 2) AS success_rate_pct,
    ROUND(AVG(r.response_time_ms), 1) AS avg_latency_ms,
    ROUND((SUM(r.total_cost) * 1000.0) / NULLIF(SUM(r.total_tokens), 0), 6) AS cost_per_1k_tokens
FROM api_requests r
JOIN ai_models m ON r.model_id = m.model_id
JOIN ai_providers p ON r.provider_id = p.provider_id
GROUP BY m.model_name, p.provider_name, m.quality_score
ORDER BY success_rate_pct DESC, cost_per_1k_tokens ASC;

-- Q19. Department ROI Calculation (Zero-Cost Safe)
SELECT
    d.department_name,
    ROUND(SUM(r.total_cost), 4) AS ai_cost_usd,
    ROUND(SUM(r.estimated_revenue), 4) AS estimated_revenue_usd,
    ROUND(SUM(r.estimated_revenue) - SUM(r.total_cost), 4) AS net_benefit_usd,
    ROUND(
        CASE WHEN SUM(r.total_cost) > 0
             THEN ((SUM(r.estimated_revenue) - SUM(r.total_cost)) / SUM(r.total_cost)) * 100.0
             ELSE NULL END,
        2
    ) AS roi_pct
FROM api_requests r
JOIN departments d ON r.department_id = d.department_id
GROUP BY d.department_name
ORDER BY roi_pct DESC;

-- Q20. Top 10 Users by API Cost
SELECT
    r.user_id,
    d.department_name,
    u.country,
    COUNT(*) AS total_requests,
    ROUND(SUM(r.total_cost), 4) AS total_spend_usd,
    ROUND(SUM(r.estimated_revenue), 4) AS total_revenue_usd
FROM api_requests r
JOIN users u ON r.user_id = u.user_id
JOIN departments d ON r.department_id = d.department_id
GROUP BY r.user_id, d.department_name, u.country
ORDER BY total_spend_usd DESC
LIMIT 10;

-- Q21. Month-over-Month Spending Growth Rate (CTE + LAG Window Function)
WITH monthly_totals AS (
    SELECT
        SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 7) AS fiscal_month,
        ROUND(SUM(total_cost), 4) AS monthly_spend
    FROM api_requests
    GROUP BY SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 7)
)
SELECT
    fiscal_month,
    monthly_spend,
    LAG(monthly_spend) OVER (ORDER BY fiscal_month) AS prev_month_spend,
    ROUND(
        CASE WHEN LAG(monthly_spend) OVER (ORDER BY fiscal_month) > 0
             THEN ((monthly_spend - LAG(monthly_spend) OVER (ORDER BY fiscal_month))
                   / LAG(monthly_spend) OVER (ORDER BY fiscal_month)) * 100.0
             ELSE NULL END,
        2
    ) AS mom_growth_pct
FROM monthly_totals
ORDER BY fiscal_month;

-- Q22. Cumulative Monthly Spending (Running Total Window Function)
WITH monthly_totals AS (
    SELECT
        SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 7) AS fiscal_month,
        ROUND(SUM(total_cost), 4) AS monthly_spend
    FROM api_requests
    GROUP BY SUBSTR(CAST(timestamp AS VARCHAR(32)), 1, 7)
)
SELECT
    fiscal_month,
    monthly_spend,
    ROUND(SUM(monthly_spend) OVER (ORDER BY fiscal_month), 4) AS cumulative_spend_usd
FROM monthly_totals
ORDER BY fiscal_month;

-- Q23. Application-Level Usage Trends Across Request Types
SELECT
    application_name,
    request_type,
    COUNT(*) AS call_count,
    ROUND(AVG(total_tokens), 1) AS avg_tokens,
    ROUND(SUM(total_cost), 4) AS total_spend_usd
FROM api_requests
GROUP BY application_name, request_type
ORDER BY total_spend_usd DESC
LIMIT 15;

-- Q24. Expensive Requests with Low Business Value
SELECT
    r.request_id,
    r.timestamp,
    d.department_name,
    m.model_name,
    r.request_type,
    r.total_tokens,
    r.total_cost,
    r.business_value,
    r.estimated_revenue
FROM api_requests r
JOIN departments d ON r.department_id = d.department_id
JOIN ai_models m ON r.model_id = m.model_id
WHERE r.business_value = 'Low'
  AND r.total_cost > (SELECT AVG(total_cost) * 3.0 FROM api_requests)
ORDER BY r.total_cost DESC
LIMIT 25;

-- Q25. Department-Wise Average Request Cost & Cost Tier Classification
SELECT
    d.department_name,
    COUNT(*) AS total_requests,
    ROUND(AVG(r.total_cost), 6) AS avg_request_cost_usd,
    ROUND(MAX(r.total_cost), 4) AS max_request_cost_usd,
    CASE
        WHEN AVG(r.total_cost) >= 0.015 THEN 'High Cost Intensity'
        WHEN AVG(r.total_cost) >= 0.008 THEN 'Moderate Cost Intensity'
        ELSE 'Cost-Efficient'
    END AS cost_profile
FROM api_requests r
JOIN departments d ON r.department_id = d.department_id
GROUP BY d.department_name
ORDER BY avg_request_cost_usd DESC;
