"""
Plotly chart builders for ERP Sales Forecasting Dashboard.
All charts use a consistent dark-themed enterprise design.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional

# ─── Design tokens ────────────────────────────────────────────────────────────
COLORS = {
    "primary":    "#6C63FF",
    "secondary":  "#00C9A7",
    "warning":    "#FF6B6B",
    "prophet":    "#6C63FF",
    "xgboost":    "#00C9A7",
    "actual":     "#E2E8F0",
    "grid":       "rgba(255,255,255,0.06)",
    "bg":         "#0F172A",
    "card_bg":    "#1E293B",
    "text":       "#E2E8F0",
    "text_muted": "#94A3B8",
}

LAYOUT_BASE = dict(
    paper_bgcolor=COLORS["bg"],
    plot_bgcolor=COLORS["bg"],
    font=dict(family="Inter, sans-serif", color=COLORS["text"], size=13),
    margin=dict(l=60, r=40, t=50, b=50),
    legend=dict(
        bgcolor="rgba(30,41,59,0.8)",
        bordercolor="rgba(255,255,255,0.1)",
        borderwidth=1,
        font=dict(size=12),
    ),
    xaxis=dict(
        gridcolor=COLORS["grid"],
        zerolinecolor=COLORS["grid"],
        tickfont=dict(color=COLORS["text_muted"]),
    ),
    yaxis=dict(
        gridcolor=COLORS["grid"],
        zerolinecolor=COLORS["grid"],
        tickfont=dict(color=COLORS["text_muted"]),
        tickprefix="$",
        tickformat=",.0f",
    ),
)


def forecast_chart(
    history: pd.DataFrame,
    prophet_forecast: Optional[pd.DataFrame] = None,
    xgb_forecast: Optional[pd.DataFrame] = None,
    xgb_test: Optional[pd.DataFrame] = None,
    title: str = "Revenue Forecast",
) -> go.Figure:
    """
    Main forecast chart showing historical data + Prophet + XGBoost predictions.
    """
    fig = go.Figure()

    # Historical actuals
    fig.add_trace(go.Scatter(
        x=history["ds"], y=history["y"],
        name="Actual Revenue",
        line=dict(color=COLORS["actual"], width=1.5),
        opacity=0.85,
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Revenue: $%{y:,.0f}<extra></extra>",
    ))

    # Prophet forecast
    if prophet_forecast is not None:
        future_prophet = prophet_forecast[prophet_forecast["ds"] > history["ds"].max()]
        hist_prophet   = prophet_forecast[prophet_forecast["ds"] <= history["ds"].max()]

        # Confidence band
        fig.add_trace(go.Scatter(
            x=pd.concat([future_prophet["ds"], future_prophet["ds"][::-1]]),
            y=pd.concat([future_prophet["yhat_upper"], future_prophet["yhat_lower"][::-1]]),
            fill="toself",
            fillcolor="rgba(108,99,255,0.12)",
            line=dict(color="rgba(0,0,0,0)"),
            name="Prophet 95% CI",
            showlegend=True,
            hoverinfo="skip",
        ))

        fig.add_trace(go.Scatter(
            x=future_prophet["ds"], y=future_prophet["yhat"],
            name="Prophet Forecast",
            line=dict(color=COLORS["prophet"], width=2.5, dash="dash"),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>Prophet: $%{y:,.0f}<extra></extra>",
        ))

    # XGBoost test performance + future
    if xgb_test is not None:
        fig.add_trace(go.Scatter(
            x=xgb_test["ds"], y=xgb_test["yhat"],
            name="XGBoost (test)",
            line=dict(color=COLORS["xgboost"], width=1.5, dash="dot"),
            opacity=0.7,
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>XGBoost: $%{y:,.0f}<extra></extra>",
        ))

    if xgb_forecast is not None:
        fig.add_trace(go.Scatter(
            x=xgb_forecast["ds"], y=xgb_forecast["yhat"],
            name="XGBoost Forecast",
            line=dict(color=COLORS["xgboost"], width=2.5, dash="dash"),
            hovertemplate="<b>%{x|%b %d, %Y}</b><br>XGBoost: $%{y:,.0f}<extra></extra>",
        ))

    # Forecast start line
    cutoff_date = history["ds"].max()
    fig.add_vline(
        x=cutoff_date,
        line=dict(color="rgba(255,255,255,0.3)", width=1, dash="dot"),
        annotation=dict(text="Forecast Start", font=dict(color=COLORS["text_muted"], size=11)),
    )

    fig.update_layout(
        **LAYOUT_BASE,
        title=dict(text=title, font=dict(size=16, color=COLORS["text"]), x=0.01),
        height=420,
        hovermode="x unified",
    )

    return fig


def revenue_by_region(df: pd.DataFrame) -> go.Figure:
    """Bar chart of revenue breakdown by region."""
    region_data = (
        df.groupby("region")["net_revenue"]
        .sum()
        .sort_values(ascending=True)
        .reset_index()
    )

    palette = ["#6C63FF", "#00C9A7", "#FF6B6B", "#FBBF24", "#60A5FA"]

    fig = go.Figure(go.Bar(
        x=region_data["net_revenue"],
        y=region_data["region"],
        orientation="h",
        marker=dict(
            color=palette[:len(region_data)],
            opacity=0.85,
        ),
        text=[f"${v/1e6:.1f}M" for v in region_data["net_revenue"]],
        textposition="outside",
        textfont=dict(color=COLORS["text"], size=12),
        hovertemplate="<b>%{y}</b><br>Revenue: $%{x:,.0f}<extra></extra>",
    ))

    layout = {**LAYOUT_BASE}
    layout["xaxis"] = {**LAYOUT_BASE["xaxis"], "title": ""}
    layout["yaxis"] = dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=COLORS["text"]))
    fig.update_layout(**layout, title=dict(text="Revenue by Region", font=dict(size=15), x=0.01), height=300, showlegend=False)

    return fig


def revenue_by_product(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart for product-level revenue."""
    prod_data = (
        df.groupby("product")["net_revenue"]
        .sum()
        .sort_values(ascending=True)
        .reset_index()
    )

    fig = go.Figure(go.Bar(
        x=prod_data["net_revenue"],
        y=prod_data["product"],
        orientation="h",
        marker=dict(
            color=COLORS["secondary"],
            opacity=0.8,
            line=dict(color="rgba(0,201,167,0.5)", width=1),
        ),
        text=[f"${v/1e6:.1f}M" for v in prod_data["net_revenue"]],
        textposition="outside",
        textfont=dict(color=COLORS["text"], size=12),
        hovertemplate="<b>%{y}</b><br>Revenue: $%{x:,.0f}<extra></extra>",
    ))

    layout = {**LAYOUT_BASE}
    layout["xaxis"] = {**LAYOUT_BASE["xaxis"], "title": ""}
    layout["yaxis"] = dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=COLORS["text"]))
    fig.update_layout(**layout, title=dict(text="Revenue by Product Line", font=dict(size=15), x=0.01), height=300, showlegend=False)

    return fig


def monthly_heatmap(df: pd.DataFrame) -> go.Figure:
    """Revenue heatmap — Year × Month."""
    monthly = (
        df.groupby(["year", "month"])["net_revenue"]
        .sum()
        .reset_index()
        .pivot(index="year", columns="month", values="net_revenue")
    )

    month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    fig = go.Figure(go.Heatmap(
        z=monthly.values,
        x=month_labels[:monthly.shape[1]],
        y=monthly.index.tolist(),
        colorscale="Purp",
        hoverongaps=False,
        hovertemplate="<b>%{y} %{x}</b><br>Revenue: $%{z:,.0f}<extra></extra>",
        showscale=True,
        colorbar=dict(
            tickprefix="$",
            tickformat=".2s",
            tickfont=dict(color=COLORS["text_muted"]),
            bgcolor=COLORS["card_bg"],
        ),
    ))

    layout = {**LAYOUT_BASE}
    layout["xaxis"] = dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=COLORS["text"]))
    layout["yaxis"] = dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(color=COLORS["text"]), tickprefix="", tickformat="d")
    fig.update_layout(**layout, title=dict(text="Monthly Revenue Heatmap", font=dict(size=15), x=0.01), height=250)

    return fig


def model_comparison_chart(
    prophet_metrics: dict,
    xgb_metrics: dict,
) -> go.Figure:
    """Radar / grouped bar chart comparing Prophet vs XGBoost accuracy."""
    metrics = ["MAE", "MAPE", "RMSE"]

    p_vals = [prophet_metrics.get(m, 0) for m in metrics]
    x_vals = [xgb_metrics.get(m, 0) for m in metrics]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Prophet",
        x=metrics,
        y=p_vals,
        marker_color=COLORS["prophet"],
        opacity=0.85,
        text=[f"{v:,.1f}" for v in p_vals],
        textposition="outside",
        textfont=dict(color=COLORS["text"]),
    ))

    fig.add_trace(go.Bar(
        name="XGBoost",
        x=metrics,
        y=x_vals,
        marker_color=COLORS["xgboost"],
        opacity=0.85,
        text=[f"{v:,.1f}" for v in x_vals],
        textposition="outside",
        textfont=dict(color=COLORS["text"]),
    ))

    layout = {**LAYOUT_BASE}
    layout["yaxis"] = {**LAYOUT_BASE["yaxis"], "tickprefix": "", "tickformat": ","}
    fig.update_layout(**layout, title=dict(text="Model Accuracy Comparison", font=dict(size=15), x=0.01), height=280, barmode="group")

    return fig


def top_salesperson_chart(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Leaderboard bar chart for top salespeople."""
    sp_data = (
        df.groupby("salesperson")["net_revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(top_n)
        .reset_index()
    )

    fig = go.Figure(go.Bar(
        x=sp_data["salesperson"],
        y=sp_data["net_revenue"],
        marker=dict(
            color=sp_data["net_revenue"],
            colorscale="Purp",
            opacity=0.85,
        ),
        text=[f"${v/1e3:.0f}K" for v in sp_data["net_revenue"]],
        textposition="outside",
        textfont=dict(color=COLORS["text"]),
        hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.0f}<extra></extra>",
    ))

    layout = {**LAYOUT_BASE}
    layout["xaxis"] = {**LAYOUT_BASE["xaxis"], "tickangle": -30}
    fig.update_layout(**layout, title=dict(text=f"Top {top_n} Salespersons", font=dict(size=15), x=0.01), height=300, showlegend=False)

    return fig
