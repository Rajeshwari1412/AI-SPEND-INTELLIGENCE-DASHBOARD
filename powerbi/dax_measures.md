# AICostIQ — Power BI DAX Measures Library

Import `fact_api_requests.csv` (or `v_powerbi_api_requests`) and `summary_department_monthly_budget.csv` (plus dimension tables) into Power BI Desktop, create a `Calendar` table if desired, and add the following **16 DAX measures**.

> **Note:** These DAX formulas are designed to be pasted into Power BI Desktop under **Modeling → New Measure**. Power BI `.pbix` report layouts are assembled in Power BI Desktop using these exported datasets and measures.

```dax
-- 1. Total AI Cost
Total AI Cost = SUM(fact_api_requests[total_cost])

-- 2. Total Requests
Total Requests = COUNTROWS(fact_api_requests)

-- 3. Total Tokens
Total Tokens = SUM(fact_api_requests[total_tokens])

-- 4. Average Request Cost
Average Request Cost = DIVIDE([Total AI Cost], [Total Requests], 0)

-- 5. Average Tokens per Request
Average Tokens per Request = DIVIDE([Total Tokens], [Total Requests], 0)

-- 6. Total Revenue (Attributed Business Value)
Total Revenue = SUM(fact_api_requests[estimated_revenue])

-- 7. Net Benefit
Net Benefit = [Total Revenue] - [Total AI Cost]

-- 8. ROI Percentage (Zero-Cost Safe)
ROI Percentage = DIVIDE([Total Revenue] - [Total AI Cost], [Total AI Cost], BLANK())

-- 9. Monthly AI Cost (respects Calendar or fiscal_month filter)
Monthly AI Cost =
CALCULATE(
    [Total AI Cost],
    ALLEXCEPT(fact_api_requests, fact_api_requests[fiscal_month])
)

-- 10. Previous Month Cost (requires a marked Date table named 'Calendar')
Previous Month Cost =
CALCULATE(
    [Total AI Cost],
    PREVIOUSMONTH('Calendar'[Date])
)

-- 11. Month-over-Month Growth (%)
Month-over-Month Growth =
DIVIDE(
    [Total AI Cost] - [Previous Month Cost],
    [Previous Month Cost],
    BLANK()
)

-- 12. Budget Utilization (%)
Budget Utilization =
DIVIDE(
    [Total AI Cost],
    SUM(dim_budgets[monthly_budget_usd]),
    BLANK()
)

-- 13. Total Failed Requests (failed + rate_limited + timeout)
Total Failed Requests =
CALCULATE(
    COUNTROWS(fact_api_requests),
    fact_api_requests[status] <> "success"
)

-- 14. Average Response Time (ms)
Average Response Time = AVERAGE(fact_api_requests[response_time_ms])

-- 15. Cost per 1,000 Tokens
Cost per 1000 Tokens =
DIVIDE([Total AI Cost] * 1000, [Total Tokens], 0)

-- 16. Cumulative AI Cost Over Time
Cumulative AI Cost =
CALCULATE(
    [Total AI Cost],
    FILTER(
        ALLSELECTED('Calendar'[Date]),
        'Calendar'[Date] <= MAX('Calendar'[Date])
    )
)
```
