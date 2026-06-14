"""
X-ERP Sales Forecasting Dashboard
===================================
A cloud-accessible Streamlit dashboard that:
  1. Generates / loads ERP sales data
  2. Trains Prophet + XGBoost forecasting models
  3. Displays interactive Plotly charts with sidebar filters
  4. Exports forecasts to CSV / PDF

Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import io
import time
from datetime import date, timedelta

# ── Local modules ──────────────────────────────────────────────────────────────
from data.generator import generate_erp_sales, aggregate_daily
from models.prophet_model import build_prophet_forecast
from models.xgboost_model import train_xgboost
from utils.charts import (
    forecast_chart,
    revenue_by_region,
    revenue_by_product,
    monthly_heatmap,
    model_comparison_chart,
    top_salesperson_chart,
)
from utils.helpers import compute_kpis, format_value, filter_dataframe, get_forecast_summary

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="X-ERP | Sales Forecasting",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background-color: #0F172A; }
  [data-testid="stSidebar"]          { background-color: #1E293B; border-right: 1px solid rgba(255,255,255,0.08); }
  [data-testid="stHeader"]           { background-color: #0F172A; }
  .main .block-container              { padding-top: 1.5rem; padding-bottom: 2rem; }

  /* KPI Cards */
  .kpi-card {
    background: #1E293B;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    text-align: left;
  }
  .kpi-label  { font-size: 12px; color: #94A3B8; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }
  .kpi-value  { font-size: 26px; font-weight: 700; color: #E2E8F0; line-height: 1.1; }
  .kpi-delta  { font-size: 12px; margin-top: 4px; }
  .delta-pos  { color: #00C9A7; }
  .delta-neg  { color: #FF6B6B; }
  .delta-neu  { color: #94A3B8; }

  /* Section headers */
  .section-title {
    font-size: 14px; font-weight: 600; color: #94A3B8;
    text-transform: uppercase; letter-spacing: 0.08em;
    margin: 1.5rem 0 0.5rem;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    padding-bottom: 6px;
  }

  /* Forecast summary box */
  .forecast-box {
    background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(0,201,167,0.08));
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 12px;
    padding: 1rem 1.3rem;
  }

  /* Sidebar labels */
  .sidebar-label { font-size: 11px; color: #64748B; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 2px; }

  /* Hide Streamlit branding */
  #MainMenu { visibility: hidden; }
  footer     { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Data loading (cached) ────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data(n_records: int = 5000) -> pd.DataFrame:
    return generate_erp_sales(n_records=n_records)


@st.cache_data(show_spinner=False)
def run_prophet(_daily_df: pd.DataFrame, horizon: int):
    return build_prophet_forecast(_daily_df, periods=horizon)


@st.cache_data(show_spinner=False)
def run_xgboost(_daily_df: pd.DataFrame, horizon: int):
    return train_xgboost(_daily_df, forecast_horizon=horizon)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://via.placeholder.com/180x40/1E293B/6C63FF?text=X-ERP+Analytics", use_column_width=True)
    st.markdown("---")

    st.markdown("### ⚙️ Data Settings")
    n_records = st.slider("Transaction Records", 1000, 10000, 5000, 500,
                          help="More records = richer model but slower training")

    st.markdown("### 🔮 Forecast Settings")
    forecast_horizon = st.selectbox("Forecast Horizon", [30, 60, 90, 180], index=2,
                                     format_func=lambda x: f"{x} days")
    run_prophet_model = st.checkbox("Run Prophet Model", value=True)
    run_xgb_model     = st.checkbox("Run XGBoost Model", value=True)

    st.markdown("### 🔍 Filters")

    raw_df = load_data(n_records)

    all_regions  = sorted(raw_df["region"].unique().tolist())
    all_products = sorted(raw_df["product"].unique().tolist())

    selected_regions  = st.multiselect("Regions",  all_regions,  default=all_regions)
    selected_products = st.multiselect("Products", all_products, default=all_products)

    min_date = raw_df["date"].min().date()
    max_date = raw_df["date"].max().date()
    date_range = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    st.markdown("---")
    st.markdown(
        "<small style='color:#475569'>X-ERP Analytics v1.0<br>Cloud-based · Real-time</small>",
        unsafe_allow_html=True,
    )


# ─── Apply filters ────────────────────────────────────────────────────────────
df = filter_dataframe(raw_df, selected_regions, selected_products, date_range if len(date_range) == 2 else None)

if df.empty:
    st.error("No data matches the selected filters. Please adjust your selections.")
    st.stop()

daily_df = aggregate_daily(df)

# ─── Header ───────────────────────────────────────────────────────────────────
col_title, col_refresh = st.columns([5, 1])
with col_title:
    st.markdown("## 📊 ERP Sales Forecasting Dashboard")
    st.markdown(f"<span style='color:#64748B; font-size:13px'>{len(df):,} transactions · {df['date'].min().strftime('%b %d, %Y')} – {df['date'].max().strftime('%b %d, %Y')}</span>",
                unsafe_allow_html=True)
with col_refresh:
    if st.button("🔄 Refresh"):
        st.cache_data.clear()
        st.rerun()

st.markdown("---")

# ─── KPI Cards ────────────────────────────────────────────────────────────────
kpis = compute_kpis(df)
kpi_cols = st.columns(len(kpis))

for col, (name, data) in zip(kpi_cols, kpis.items()):
    val_str = format_value(data["value"], data["format"])
    delta_pct = data["delta_pct"]

    if delta_pct > 0:
        delta_html = f'<div class="kpi-delta delta-pos">▲ {delta_pct:.1f}% vs prior period</div>'
    elif delta_pct < 0:
        delta_html = f'<div class="kpi-delta delta-neg">▼ {abs(delta_pct):.1f}% vs prior period</div>'
    else:
        delta_html = '<div class="kpi-delta delta-neu">— no change</div>'

    col.markdown(f"""
    <div class="kpi-card">
      <div class="kpi-label">{name}</div>
      <div class="kpi-value">{val_str}</div>
      {delta_html}
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Model Training ───────────────────────────────────────────────────────────
prophet_forecast = prophet_metrics = None
xgb_model = xgb_test_df = xgb_future_df = xgb_metrics = None

tabs = st.tabs(["🔮 Forecast", "📈 Revenue Analysis", "🏆 Performance", "📤 Export"])

with tabs[0]:
    st.markdown('<div class="section-title">Model Training</div>', unsafe_allow_html=True)

    train_cols = st.columns(2)

    with train_cols[0]:
        if run_prophet_model:
            with st.spinner("Training Prophet model..."):
                try:
                    _, prophet_forecast, prophet_metrics = run_prophet(daily_df, forecast_horizon)
                    st.success(f"✅ Prophet trained — MAPE: {prophet_metrics.get('MAPE', 'N/A'):.1f}%")
                except Exception as e:
                    st.warning(f"Prophet unavailable: {e}. Install with `pip install prophet`.")

    with train_cols[1]:
        if run_xgb_model:
            with st.spinner("Training XGBoost model..."):
                try:
                    xgb_model, xgb_test_df, xgb_future_df, xgb_metrics = run_xgboost(daily_df, forecast_horizon)
                    st.success(f"✅ XGBoost trained — MAPE: {xgb_metrics.get('MAPE', 'N/A'):.1f}%")
                except Exception as e:
                    st.error(f"XGBoost error: {e}")

    # ── Forecast summary box ──────────────────────────────────────────────────
    if (prophet_forecast is not None or xgb_future_df is not None):
        p_fc = prophet_forecast[prophet_forecast["ds"] > daily_df["ds"].max()] if prophet_forecast is not None else pd.DataFrame()
        x_fc = xgb_future_df if xgb_future_df is not None else pd.DataFrame()

        if not p_fc.empty and not x_fc.empty:
            summary = get_forecast_summary(p_fc, x_fc, daily_df)
            s1, s2, s3 = st.columns(3)
            with s1:
                st.metric("Last 30 Days (Actual)", f"${summary['last_30_actual']:,.0f}")
            with s2:
                st.metric(
                    "Next 30 Days — Prophet",
                    f"${summary['prophet_next_30']:,.0f}",
                    delta=f"{summary['prophet_growth']:+.1f}%",
                )
            with s3:
                st.metric(
                    "Next 30 Days — XGBoost",
                    f"${summary['xgb_next_30']:,.0f}",
                    delta=f"{summary['xgb_growth']:+.1f}%",
                )

    # ── Main forecast chart ───────────────────────────────────────────────────
    st.markdown('<div class="section-title">Revenue Forecast</div>', unsafe_allow_html=True)

    fig_forecast = forecast_chart(
        history=daily_df,
        prophet_forecast=prophet_forecast,
        xgb_forecast=xgb_future_df,
        xgb_test=xgb_test_df,
        title="ERP Daily Revenue — Historical + Forecast",
    )
    st.plotly_chart(fig_forecast, use_container_width=True)

    # ── Feature importance ────────────────────────────────────────────────────
    if xgb_metrics and "feature_importance" in xgb_metrics:
        with st.expander("🔍 XGBoost Feature Importance"):
            fi_df = xgb_metrics["feature_importance"]
            st.bar_chart(fi_df.set_index("feature")["importance"].head(12))

with tabs[1]:
    st.markdown('<div class="section-title">Revenue Breakdown</div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(revenue_by_region(df), use_container_width=True)
    with right:
        st.plotly_chart(revenue_by_product(df), use_container_width=True)

    st.plotly_chart(monthly_heatmap(df), use_container_width=True)
    st.plotly_chart(top_salesperson_chart(df), use_container_width=True)

    # ── Quarterly trend table ─────────────────────────────────────────────────
    st.markdown('<div class="section-title">Quarterly Revenue Summary</div>', unsafe_allow_html=True)
    quarterly = (
        df.groupby(["year", "quarter"])
        .agg(
            Revenue=("net_revenue", "sum"),
            Orders=("order_id", "nunique"),
            Avg_Order_Value=("net_revenue", "mean"),
        )
        .reset_index()
    )
    quarterly["Revenue"]         = quarterly["Revenue"].map("${:,.0f}".format)
    quarterly["Avg_Order_Value"] = quarterly["Avg_Order_Value"].map("${:,.0f}".format)
    quarterly.columns            = ["Year", "Quarter", "Revenue", "Orders", "Avg Order Value"]
    st.dataframe(quarterly, use_container_width=True, hide_index=True)

with tabs[2]:
    st.markdown('<div class="section-title">Model Accuracy Metrics</div>', unsafe_allow_html=True)

    if prophet_metrics or xgb_metrics:
        m1, m2 = st.columns(2)

        with m1:
            st.markdown("**🔵 Prophet**")
            if prophet_metrics:
                for k, v in prophet_metrics.items():
                    if k != "feature_importance":
                        st.metric(k, v)
            else:
                st.info("Prophet not trained.")

        with m2:
            st.markdown("**🟢 XGBoost**")
            if xgb_metrics:
                for k, v in xgb_metrics.items():
                    if k != "feature_importance":
                        st.metric(k, v)
            else:
                st.info("XGBoost not trained.")

        if prophet_metrics and xgb_metrics:
            st.plotly_chart(
                model_comparison_chart(prophet_metrics, xgb_metrics),
                use_container_width=True,
            )

        # Metric explanations
        with st.expander("ℹ️ Understanding these metrics"):
            st.markdown("""
| Metric | What it means | Lower is better |
|--------|--------------|----------------|
| **MAE** | Mean Absolute Error — average dollar error per day | ✅ |
| **MAPE** | Mean Absolute % Error — error as % of actual value | ✅ |
| **RMSE** | Root Mean Squared Error — penalises large errors more | ✅ |
| **R²** | How much variance the model explains (1.0 = perfect) | ❌ Higher is better |
| **Interval Coverage %** | % of actuals within Prophet's 95% confidence band | Should be ~95% |
            """)
    else:
        st.info("Enable at least one model in the sidebar to see performance metrics.")

with tabs[3]:
    st.markdown('<div class="section-title">Export Data</div>', unsafe_allow_html=True)

    ex1, ex2, ex3 = st.columns(3)

    with ex1:
        st.markdown("**📁 Raw Transactions**")
        csv_raw = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download CSV",
            data=csv_raw,
            file_name=f"erp_transactions_{date.today()}.csv",
            mime="text/csv",
        )

    with ex2:
        st.markdown("**📁 Daily Aggregated**")
        csv_daily = daily_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download CSV",
            data=csv_daily,
            file_name=f"erp_daily_{date.today()}.csv",
            mime="text/csv",
        )

    with ex3:
        st.markdown("**📁 Forecast Output**")
        frames = []
        if prophet_forecast is not None:
            pf = prophet_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
            pf["model"] = "Prophet"
            frames.append(pf)
        if xgb_future_df is not None:
            xf = xgb_future_df[["ds", "yhat"]].copy()
            xf[["yhat_lower", "yhat_upper"]] = np.nan
            xf["model"] = "XGBoost"
            frames.append(xf)

        if frames:
            combined = pd.concat(frames).sort_values(["model", "ds"])
            csv_fc = combined.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Forecast CSV",
                data=csv_fc,
                file_name=f"erp_forecast_{date.today()}.csv",
                mime="text/csv",
            )
        else:
            st.info("Train at least one model to export forecast data.")

    st.markdown("---")
    st.markdown('<div class="section-title">Data Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.sort_values("date", ascending=False).head(100), use_container_width=True)
