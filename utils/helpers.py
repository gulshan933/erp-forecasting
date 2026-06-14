"""
Helper utilities: KPI computation, formatting, and data filtering.
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional


def compute_kpis(df: pd.DataFrame) -> Dict:
    """
    Compute core ERP sales KPIs from transaction data.

    Returns dict of KPI name → (value, delta_vs_prior_period, delta_pct)
    """
    if df.empty:
        return {}

    total_revenue   = df["net_revenue"].sum()
    total_orders    = df["order_id"].nunique()
    avg_order_value = total_revenue / max(total_orders, 1)
    unique_products = df["product"].nunique()

    # Period-over-period comparison (split into halves)
    df_sorted   = df.sort_values("date")
    midpoint    = df_sorted["date"].median()
    prior_rev   = df_sorted[df_sorted["date"] <= midpoint]["net_revenue"].sum()
    current_rev = df_sorted[df_sorted["date"] > midpoint]["net_revenue"].sum()
    rev_delta   = current_rev - prior_rev
    rev_delta_pct = (rev_delta / max(prior_rev, 1)) * 100

    prior_orders   = df_sorted[df_sorted["date"] <= midpoint]["order_id"].nunique()
    current_orders = df_sorted[df_sorted["date"] > midpoint]["order_id"].nunique()
    orders_delta   = current_orders - prior_orders
    orders_delta_pct = (orders_delta / max(prior_orders, 1)) * 100

    # Win rate approximation (orders > avg order value)
    high_value_pct = (df["net_revenue"] > avg_order_value).mean() * 100

    return {
        "Total Revenue": {
            "value": total_revenue,
            "delta": rev_delta,
            "delta_pct": rev_delta_pct,
            "format": "currency",
        },
        "Total Orders": {
            "value": total_orders,
            "delta": orders_delta,
            "delta_pct": orders_delta_pct,
            "format": "integer",
        },
        "Avg Order Value": {
            "value": avg_order_value,
            "delta": 0,
            "delta_pct": 0,
            "format": "currency",
        },
        "High-Value Orders %": {
            "value": high_value_pct,
            "delta": 0,
            "delta_pct": 0,
            "format": "percent",
        },
    }


def format_value(value: float, fmt: str) -> str:
    """Format a number for display in KPI cards."""
    if fmt == "currency":
        if value >= 1_000_000:
            return f"${value/1_000_000:.2f}M"
        elif value >= 1_000:
            return f"${value/1_000:.1f}K"
        else:
            return f"${value:,.0f}"
    elif fmt == "integer":
        return f"{int(value):,}"
    elif fmt == "percent":
        return f"{value:.1f}%"
    else:
        return f"{value:,.2f}"


def filter_dataframe(
    df: pd.DataFrame,
    regions: Optional[list] = None,
    products: Optional[list] = None,
    date_range: Optional[Tuple] = None,
) -> pd.DataFrame:
    """Apply sidebar filters to the main DataFrame."""
    mask = pd.Series([True] * len(df), index=df.index)

    if regions:
        mask &= df["region"].isin(regions)

    if products:
        mask &= df["product"].isin(products)

    if date_range and len(date_range) == 2:
        start, end = date_range
        mask &= (df["date"] >= pd.to_datetime(start)) & (df["date"] <= pd.to_datetime(end))

    return df[mask].copy()


def get_forecast_summary(
    prophet_forecast: pd.DataFrame,
    xgb_forecast: pd.DataFrame,
    history: pd.DataFrame,
) -> Dict:
    """
    Summarise the next-period forecast from both models.

    Returns dict with predicted revenue, growth %, and ensemble estimate.
    """
    last_30_actual = history.sort_values("ds").tail(30)["y"].sum()

    prophet_next_30 = prophet_forecast.sort_values("ds").head(30)["yhat"].sum()
    xgb_next_30     = xgb_forecast.sort_values("ds").head(30)["yhat"].sum()
    ensemble_30      = (prophet_next_30 + xgb_next_30) / 2

    prophet_growth  = ((prophet_next_30 - last_30_actual) / max(last_30_actual, 1)) * 100
    xgb_growth      = ((xgb_next_30 - last_30_actual) / max(last_30_actual, 1)) * 100
    ensemble_growth = ((ensemble_30 - last_30_actual) / max(last_30_actual, 1)) * 100

    return {
        "last_30_actual":    last_30_actual,
        "prophet_next_30":   prophet_next_30,
        "xgb_next_30":       xgb_next_30,
        "ensemble_30":       ensemble_30,
        "prophet_growth":    prophet_growth,
        "xgb_growth":        xgb_growth,
        "ensemble_growth":   ensemble_growth,
    }
