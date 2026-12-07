"""
AICostIQ Central Configuration Module.

Stores project paths, database settings, AI model pricing catalog,
department metadata, monthly budgets, and dataset schema constants.
"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Directory Paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXPORTS_DATA_DIR = DATA_DIR / "exports"
DATABASE_DIR = BASE_DIR / "database"
DOCS_DIR = BASE_DIR / "docs"
SCREENSHOTS_DIR = DOCS_DIR / "screenshots"

# Key File Paths
RAW_DATASET_PATH = RAW_DATA_DIR / "ai_usage_raw.csv"
CLEAN_DATASET_PATH = PROCESSED_DATA_DIR / "ai_usage_clean.csv"
SCHEMA_SQL_PATH = DATABASE_DIR / "schema.sql"
QUERIES_SQL_PATH = DATABASE_DIR / "queries.sql"

# Database Configuration (PostgreSQL primary, SQLite fallback)
DB_BACKEND = os.getenv("DB_BACKEND", "sqlite").strip().lower()
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")
POSTGRES_DB = os.getenv("POSTGRES_DB", "aicostiq")
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
SQLITE_DB_PATH = BASE_DIR / os.getenv("SQLITE_DB_PATH", "data/aicostiq.db")

# Optional LLM key (never required for core functionality)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

# Reproducibility & Dataset Defaults
RANDOM_SEED = 42
DEFAULT_RECORD_COUNT = 12000
DATASET_START_DATE = "2026-06-01"
DATASET_END_DATE = "2026-11-30"

# Expected Canonical Columns (20 columns)
REQUIRED_COLUMNS = [
    "request_id",
    "timestamp",
    "user_id",
    "department",
    "team",
    "application_name",
    "provider",
    "model_name",
    "request_type",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "input_cost",
    "output_cost",
    "total_cost",
    "response_time_ms",
    "status",
    "country",
    "business_value",
    "estimated_revenue",
]

# AI Providers Reference Catalog
PROVIDERS_CATALOG = {
    "OpenAI": {
        "website": "https://openai.com",
        "support_tier": "Enterprise",
    },
    "Anthropic": {
        "website": "https://anthropic.com",
        "support_tier": "Enterprise",
    },
    "Google": {
        "website": "https://ai.google.dev",
        "support_tier": "Enterprise",
    },
    "Meta": {
        "website": "https://llama.meta.com",
        "support_tier": "Hosted API",
    },
}

# Realistic Model Catalog (Costs in USD per 1,000,000 tokens)
MODEL_CATALOG = {
    "gpt-4o": {
        "provider": "OpenAI",
        "input_cost_per_1m": 2.50,
        "output_cost_per_1m": 10.00,
        "context_window": 128000,
        "quality_tier": "Flagship",
        "base_latency_ms": 950,
        "quality_score": 9.2,
    },
    "gpt-4o-mini": {
        "provider": "OpenAI",
        "input_cost_per_1m": 0.15,
        "output_cost_per_1m": 0.60,
        "context_window": 128000,
        "quality_tier": "Efficient",
        "base_latency_ms": 480,
        "quality_score": 8.4,
    },
    "gpt-4-turbo": {
        "provider": "OpenAI",
        "input_cost_per_1m": 10.00,
        "output_cost_per_1m": 30.00,
        "context_window": 128000,
        "quality_tier": "Legacy Heavy",
        "base_latency_ms": 1450,
        "quality_score": 8.9,
    },
    "claude-3-5-sonnet": {
        "provider": "Anthropic",
        "input_cost_per_1m": 3.00,
        "output_cost_per_1m": 15.00,
        "context_window": 200000,
        "quality_tier": "Flagship",
        "base_latency_ms": 1050,
        "quality_score": 9.4,
    },
    "claude-3-haiku": {
        "provider": "Anthropic",
        "input_cost_per_1m": 0.25,
        "output_cost_per_1m": 1.25,
        "context_window": 200000,
        "quality_tier": "Efficient",
        "base_latency_ms": 420,
        "quality_score": 8.1,
    },
    "claude-3-opus": {
        "provider": "Anthropic",
        "input_cost_per_1m": 15.00,
        "output_cost_per_1m": 75.00,
        "context_window": 200000,
        "quality_tier": "Premium Heavy",
        "base_latency_ms": 1850,
        "quality_score": 9.3,
    },
    "gemini-1.5-pro": {
        "provider": "Google",
        "input_cost_per_1m": 1.25,
        "output_cost_per_1m": 5.00,
        "context_window": 1000000,
        "quality_tier": "Balanced",
        "base_latency_ms": 920,
        "quality_score": 8.9,
    },
    "gemini-1.5-flash": {
        "provider": "Google",
        "input_cost_per_1m": 0.075,
        "output_cost_per_1m": 0.30,
        "context_window": 1000000,
        "quality_tier": "Efficient",
        "base_latency_ms": 360,
        "quality_score": 8.2,
    },
    "llama-3-70b-instruct": {
        "provider": "Meta",
        "input_cost_per_1m": 0.59,
        "output_cost_per_1m": 0.79,
        "context_window": 8192,
        "quality_tier": "Open-Weight",
        "base_latency_ms": 740,
        "quality_score": 8.3,
    },
    "llama-3-8b-instruct": {
        "provider": "Meta",
        "input_cost_per_1m": 0.10,
        "output_cost_per_1m": 0.15,
        "context_window": 8192,
        "quality_tier": "Lightweight",
        "base_latency_ms": 290,
        "quality_score": 7.5,
    },
}

# Department Definitions, Cost Centers, Monthly Budgets (USD), Teams & Applications
DEPARTMENT_CONFIG = {
    "Engineering": {
        "cost_center_code": "CC-ENG-101",
        "head_name": "Aarav Mehta",
        "monthly_budget_usd": 8.50,
        "teams": ["Platform", "Backend", "DataInfra"],
        "applications": ["CodeAssist IDE", "PR Reviewer", "LogDebugger"],
        "request_types": ["code_generation", "rag_qa", "summarization", "data_extraction"],
        "model_weights": {
            "claude-3-5-sonnet": 0.30,
            "gpt-4o": 0.22,
            "gpt-4o-mini": 0.18,
            "claude-3-opus": 0.08,
            "gemini-1.5-pro": 0.10,
            "llama-3-70b-instruct": 0.12,
        },
        "traffic_weight": 0.26,
        "user_count": 28,
    },
    "Marketing": {
        "cost_center_code": "CC-MKT-202",
        "head_name": "Sophia Lin",
        "monthly_budget_usd": 3.80,
        "teams": ["Content", "Growth", "Brand"],
        "applications": ["CampaignGen", "SEO Optimizer", "AdCopy Studio"],
        "request_types": ["content_creation", "summarization", "translation", "chat_assistant"],
        "model_weights": {
            "gpt-4o": 0.26,
            "gpt-4-turbo": 0.14,
            "gpt-4o-mini": 0.25,
            "claude-3-5-sonnet": 0.15,
            "gemini-1.5-flash": 0.20,
        },
        "traffic_weight": 0.16,
        "user_count": 18,
    },
    "Finance": {
        "cost_center_code": "CC-FIN-303",
        "head_name": "Marcus Vance",
        "monthly_budget_usd": 2.60,
        "teams": ["FP&A", "Audit", "Risk"],
        "applications": ["ReportSummarizer", "InvoiceExtractor", "ComplianceCopilot"],
        "request_types": ["data_extraction", "summarization", "rag_qa", "classification"],
        "model_weights": {
            "gpt-4o": 0.22,
            "claude-3-5-sonnet": 0.20,
            "gemini-1.5-pro": 0.28,
            "gpt-4o-mini": 0.20,
            "claude-3-opus": 0.10,
        },
        "traffic_weight": 0.10,
        "user_count": 12,
    },
    "HR": {
        "cost_center_code": "CC-HR-404",
        "head_name": "Elena Rostova",
        "monthly_budget_usd": 0.75,
        "teams": ["Recruiting", "PeopleOps"],
        "applications": ["ResumeScreener", "PolicyBot"],
        "request_types": ["classification", "summarization", "chat_assistant", "data_extraction"],
        "model_weights": {
            "gpt-4o-mini": 0.35,
            "claude-3-haiku": 0.25,
            "gemini-1.5-flash": 0.25,
            "gpt-4-turbo": 0.10,
            "llama-3-8b-instruct": 0.05,
        },
        "traffic_weight": 0.08,
        "user_count": 10,
    },
    "Customer Support": {
        "cost_center_code": "CC-SUP-505",
        "head_name": "Priya Nair",
        "monthly_budget_usd": 3.10,
        "teams": ["Tier1", "Escalations"],
        "applications": ["TicketTriage", "LiveReply Assist", "KB Search"],
        "request_types": ["chat_assistant", "classification", "summarization", "translation"],
        "model_weights": {
            "gpt-4o-mini": 0.32,
            "gemini-1.5-flash": 0.28,
            "claude-3-haiku": 0.22,
            "llama-3-8b-instruct": 0.10,
            "gpt-4o": 0.08,
        },
        "traffic_weight": 0.18,
        "user_count": 20,
    },
    "Sales": {
        "cost_center_code": "CC-SLS-606",
        "head_name": "Daniel Brooks",
        "monthly_budget_usd": 4.20,
        "teams": ["Enterprise", "SDR"],
        "applications": ["ProposalBuilder", "CallInsights", "EmailPersonalizer"],
        "request_types": ["content_creation", "summarization", "chat_assistant", "rag_qa"],
        "model_weights": {
            "gpt-4o": 0.32,
            "claude-3-5-sonnet": 0.25,
            "gpt-4o-mini": 0.25,
            "gemini-1.5-pro": 0.12,
            "gpt-4-turbo": 0.06,
        },
        "traffic_weight": 0.13,
        "user_count": 16,
    },
    "Research": {
        "cost_center_code": "CC-RND-707",
        "head_name": "Dr. Kenji Sato",
        "monthly_budget_usd": 3.80,
        "teams": ["AppliedAI", "MarketIntel"],
        "applications": ["PaperSynthesizer", "PatentAnalyzer"],
        "request_types": ["rag_qa", "summarization", "data_extraction", "code_generation"],
        "model_weights": {
            "gemini-1.5-pro": 0.26,
            "claude-3-opus": 0.14,
            "claude-3-5-sonnet": 0.24,
            "gpt-4o": 0.18,
            "llama-3-70b-instruct": 0.18,
        },
        "traffic_weight": 0.09,
        "user_count": 12,
    },
}

COUNTRIES = ["USA", "India", "UK", "Germany", "Canada", "Singapore", "Australia"]
COUNTRY_WEIGHTS = [0.34, 0.24, 0.13, 0.10, 0.08, 0.06, 0.05]

VALID_STATUSES = ["success", "failed", "rate_limited", "timeout"]
VALID_BUSINESS_VALUES = ["High", "Medium", "Low"]
