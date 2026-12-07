"""
AICostIQ Shared UI, Formatting, and Analytics Helper Utilities.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning `default` when denominator is zero or invalid."""
    try:
        if denominator is None or float(denominator) == 0.0:
            return default
        return float(numerator) / float(denominator)
    except (TypeError, ValueError, ZeroDivisionError):
        return default


def calculate_roi_pct(estimated_revenue: float, total_cost: float) -> Optional[float]:
    """
    Calculate ROI percentage: ((Estimated Revenue - AI Cost) / AI Cost) * 100.

    Returns None when AI cost is <= 0 so zero-cost edge cases never crash or mislead.
    """
    if total_cost is None or float(total_cost) <= 0.0:
        return None
    return ((float(estimated_revenue) - float(total_cost)) / float(total_cost)) * 100.0


def format_currency(value: float, decimals: int = 2) -> str:
    """Format a numeric value as USD currency."""
    if value is None or pd.isna(value):
        return "$0.00"
    val = float(value)
    if abs(val) < 1 and decimals == 2 and val != 0:
        return f"${val:,.4f}"
    return f"${val:,.{decimals}f}"


def format_number(value: float) -> str:
    """Format large integer/float counts compactly or with commas."""
    if value is None or pd.isna(value):
        return "0"
    val = float(value)
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:,.2f}M"
    return f"{int(round(val)):,}"


def format_pct(value: Optional[float], decimals: int = 1) -> str:
    """Format percentage safely, returning N/A when undefined."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):,.{decimals}f}%"


def style_plotly_figure(
    fig: go.Figure,
    dark_mode: bool = False,
    height: int = 380,
    title: Optional[str] = None,
) -> go.Figure:
    """Apply consistent SaaS-grade typography and dark/light theme styling to Plotly charts."""
    font_color = "#E2E8F0" if dark_mode else "#0F172A"
    grid_color = "rgba(148, 163, 184, 0.18)" if dark_mode else "rgba(15, 23, 42, 0.08)"
    bg_color = "rgba(0,0,0,0)"

    layout_kwargs: dict[str, Any] = {
        "height": height,
        "paper_bgcolor": bg_color,
        "plot_bgcolor": bg_color,
        "font": {"family": "Inter, Segoe UI, sans-serif", "color": font_color, "size": 12},
        "margin": {"l": 16, "r": 16, "t": 46 if title else 24, "b": 16},
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(0,0,0,0)",
        },
        "hovermode": "x unified",
    }
    if title:
        layout_kwargs["title"] = {"text": title, "font": {"size": 15, "color": font_color}, "x": 0.01}

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=False, linecolor=grid_color, tickfont={"color": font_color})
    fig.update_yaxes(gridcolor=grid_color, zerolinecolor=grid_color, tickfont={"color": font_color})
    return fig


def get_theme_css(dark_mode: bool = False) -> str:
    """Return clean SaaS CSS variables and card styling for light or dark mode."""
    if dark_mode:
        bg = "#0B1120"
        sidebar_bg = "#111827"
        card_bg = "#1E293B"
        border = "#334155"
        text = "#F1F5F9"
        muted = "#94A3B8"
        accent = "#3B82F6"
    else:
        bg = "#F8FAFC"
        sidebar_bg = "#FFFFFF"
        card_bg = "#FFFFFF"
        border = "#E2E8F0"
        text = "#0F172A"
        muted = "#64748B"
        accent = "#2563EB"

    return f"""
    <style>
    .stApp {{
        background-color: {bg};
        color: {text};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {sidebar_bg};
        border-right: 1px solid {border};
    }}
    .aicostiq-header {{
        padding: 0.75rem 1.25rem;
        border-radius: 12px;
        background: {card_bg};
        border: 1px solid {border};
        margin-bottom: 1rem;
    }}
    .aicostiq-kpi {{
        background: {card_bg};
        border: 1px solid {border};
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .aicostiq-kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {muted};
        margin-bottom: 0.35rem;
    }}
    .aicostiq-kpi-value {{
        font-size: 1.55rem;
        font-weight: 700;
        color: {text};
        line-height: 1.2;
    }}
    .aicostiq-kpi-sub {{
        font-size: 0.78rem;
        color: {accent};
        margin-top: 0.3rem;
    }}
    .aicostiq-section-note {{
        font-size: 0.88rem;
        color: {muted};
        margin-bottom: 0.75rem;
    }}
    div[data-testid="stMetric"] {{
        background: {card_bg};
        border: 1px solid {border};
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }}
    </style>
    """
