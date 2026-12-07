-- ============================================================================
-- AICostIQ Relational Database Schema
-- Compatible with PostgreSQL (Primary) and SQLite (Fallback)
-- ============================================================================

-- 1. AI Providers Table
CREATE TABLE IF NOT EXISTS ai_providers (
    provider_id INTEGER PRIMARY KEY,
    provider_name VARCHAR(64) NOT NULL UNIQUE,
    website VARCHAR(255),
    support_tier VARCHAR(64)
);

-- 2. AI Models Table
CREATE TABLE IF NOT EXISTS ai_models (
    model_id INTEGER PRIMARY KEY,
    provider_id INTEGER NOT NULL,
    model_name VARCHAR(100) NOT NULL UNIQUE,
    input_cost_per_1m NUMERIC(12, 6) NOT NULL,
    output_cost_per_1m NUMERIC(12, 6) NOT NULL,
    context_window INTEGER NOT NULL,
    quality_tier VARCHAR(64),
    quality_score NUMERIC(4, 2),
    FOREIGN KEY (provider_id) REFERENCES ai_providers(provider_id)
);

-- 3. Departments Table
CREATE TABLE IF NOT EXISTS departments (
    department_id INTEGER PRIMARY KEY,
    department_name VARCHAR(100) NOT NULL UNIQUE,
    cost_center_code VARCHAR(32) NOT NULL,
    head_name VARCHAR(100)
);

-- 4. Users Table
CREATE TABLE IF NOT EXISTS users (
    user_id VARCHAR(64) PRIMARY KEY,
    department_id INTEGER NOT NULL,
    team VARCHAR(100) NOT NULL,
    role VARCHAR(100),
    country VARCHAR(64),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    FOREIGN KEY (department_id) REFERENCES departments(department_id)
);

-- 5. Monthly Department Budgets Table
CREATE TABLE IF NOT EXISTS budgets (
    budget_id INTEGER PRIMARY KEY,
    department_id INTEGER NOT NULL,
    fiscal_month VARCHAR(7) NOT NULL,
    monthly_budget_usd NUMERIC(12, 2) NOT NULL,
    alert_threshold_pct NUMERIC(5, 2) NOT NULL DEFAULT 85.00,
    UNIQUE (department_id, fiscal_month),
    FOREIGN KEY (department_id) REFERENCES departments(department_id)
);

-- 6. Fact Table: AI API Requests
CREATE TABLE IF NOT EXISTS api_requests (
    request_id VARCHAR(64) PRIMARY KEY,
    timestamp TIMESTAMP NOT NULL,
    user_id VARCHAR(64) NOT NULL,
    department_id INTEGER NOT NULL,
    provider_id INTEGER NOT NULL,
    model_id INTEGER NOT NULL,
    team VARCHAR(100) NOT NULL,
    application_name VARCHAR(100) NOT NULL,
    request_type VARCHAR(64) NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    input_cost NUMERIC(12, 6) NOT NULL,
    output_cost NUMERIC(12, 6) NOT NULL,
    total_cost NUMERIC(12, 6) NOT NULL,
    response_time_ms INTEGER NOT NULL,
    status VARCHAR(32) NOT NULL,
    country VARCHAR(64) NOT NULL,
    business_value VARCHAR(16) NOT NULL,
    estimated_revenue NUMERIC(12, 4) NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (department_id) REFERENCES departments(department_id),
    FOREIGN KEY (provider_id) REFERENCES ai_providers(provider_id),
    FOREIGN KEY (model_id) REFERENCES ai_models(model_id)
);

-- Analytical Indexes for Fast Filtering & Aggregation
CREATE INDEX IF NOT EXISTS idx_api_requests_timestamp ON api_requests(timestamp);
CREATE INDEX IF NOT EXISTS idx_api_requests_dept ON api_requests(department_id);
CREATE INDEX IF NOT EXISTS idx_api_requests_model ON api_requests(model_id);
CREATE INDEX IF NOT EXISTS idx_api_requests_provider ON api_requests(provider_id);
CREATE INDEX IF NOT EXISTS idx_api_requests_user ON api_requests(user_id);
CREATE INDEX IF NOT EXISTS idx_api_requests_status ON api_requests(status);
