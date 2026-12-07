-- ============================================================================
-- AICostIQ Power BI Analytical SQL Views
-- Compatible with both PostgreSQL and SQLite
-- ============================================================================

DROP VIEW IF EXISTS v_powerbi_api_requests;
CREATE VIEW v_powerbi_api_requests AS
SELECT
    r.request_id,
    r.timestamp,
    SUBSTR(CAST(r.timestamp AS VARCHAR(32)), 1, 10) AS request_date,
    SUBSTR(CAST(r.timestamp AS VARCHAR(32)), 1, 7) AS fiscal_month,
    r.user_id,
    d.department_name AS department,
    d.cost_center_code,
    r.team,
    r.application_name,
    p.provider_name AS provider,
    m.model_name,
    m.quality_tier,
    m.quality_score,
    r.request_type,
    r.input_tokens,
    r.output_tokens,
    r.total_tokens,
    r.input_cost,
    r.output_cost,
    r.total_cost,
    r.response_time_ms,
    r.status,
    r.country,
    r.business_value,
    r.estimated_revenue,
    (r.estimated_revenue - r.total_cost) AS net_benefit
FROM api_requests r
JOIN departments d ON r.department_id = d.department_id
JOIN ai_providers p ON r.provider_id = p.provider_id
JOIN ai_models m ON r.model_id = m.model_id;

DROP VIEW IF EXISTS v_powerbi_department_monthly_budget;
CREATE VIEW v_powerbi_department_monthly_budget AS
WITH monthly_spend AS (
    SELECT
        r.department_id,
        SUBSTR(CAST(r.timestamp AS VARCHAR(32)), 1, 7) AS fiscal_month,
        COUNT(*) AS total_requests,
        SUM(r.total_tokens) AS total_tokens,
        ROUND(SUM(r.total_cost), 4) AS actual_spend_usd,
        ROUND(SUM(r.estimated_revenue), 4) AS estimated_revenue_usd
    FROM api_requests r
    GROUP BY r.department_id, SUBSTR(CAST(r.timestamp AS VARCHAR(32)), 1, 7)
)
SELECT
    ms.fiscal_month,
    d.department_name,
    d.cost_center_code,
    ms.total_requests,
    ms.total_tokens,
    ms.actual_spend_usd,
    b.monthly_budget_usd,
    ROUND((ms.actual_spend_usd / NULLIF(b.monthly_budget_usd, 0)) * 100.0, 2) AS budget_utilization_pct,
    ms.estimated_revenue_usd
FROM monthly_spend ms
JOIN departments d ON ms.department_id = d.department_id
LEFT JOIN budgets b ON ms.department_id = b.department_id AND ms.fiscal_month = b.fiscal_month;
