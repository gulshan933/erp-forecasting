"""
Prophet Forecasting Model for ERP Sales
Uses Facebook Prophet with custom seasonality for ERP business patterns.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any


def build_prophet_forecast(
    daily_df: pd.DataFrame,
    periods: int = 90,
    include_holidays: bool = True,
) -> Tuple[Any, pd.DataFrame, Dict]:
    """
    Fit a Prophet model and generate forecast.

    Args:
        daily_df: DataFrame with 'ds' (date) and 'y' (revenue) columns
        periods: Number of days to forecast ahead
        include_holidays: Whether to add US holiday effects

    Returns:
        (model, forecast_df, metrics_dict)
    """
    try:
        from prophet import Prophet
        from prophet.diagnostics import cross_validation, performance_metrics
    except ImportError:
        raise ImportError("Install prophet: pip install prophet")

    # Train/test split — hold out last 60 days for evaluation
    cutoff = daily_df["ds"].max() - pd.Timedelta(days=60)
    train = daily_df[daily_df["ds"] <= cutoff].copy()
    test = daily_df[daily_df["ds"] > cutoff].copy()

    model = Prophet(
        changepoint_prior_scale=0.05,       # Flexibility of trend changes
        seasonality_prior_scale=10.0,        # Strength of seasonality
        holidays_prior_scale=10.0,
        seasonality_mode="multiplicative",   # Revenue grows multiplicatively
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        interval_width=0.95,
    )

    # ERP-specific quarterly seasonality (budget cycles)
    model.add_seasonality(
        name="quarterly",
        period=91.25,
        fourier_order=5,
        prior_scale=10.0,
    )

    if include_holidays:
        # Add major US holidays (ERP spending dips around these)
        holidays = make_erp_holidays(daily_df["ds"].min(), daily_df["ds"].max() + pd.Timedelta(days=periods))
        model.add_country_holidays(country_name="US")

    model.fit(train)

    # Generate future dataframe and forecast
    future = model.make_future_dataframe(periods=periods, freq="D")
    forecast = model.predict(future)

    # Evaluate on test set
    metrics = evaluate_prophet(model, test, forecast)

    return model, forecast, metrics


def evaluate_prophet(model, test_df: pd.DataFrame, forecast: pd.DataFrame) -> Dict:
    """Calculate forecast accuracy metrics on the test set."""
    if len(test_df) == 0:
        return {}

    merged = test_df.merge(
        forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]],
        on="ds",
        how="inner",
    )

    if len(merged) == 0:
        return {}

    actual = merged["y"].values
    predicted = merged["yhat"].values

    mae = np.mean(np.abs(actual - predicted))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-9))) * 100
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    r2 = 1 - np.sum((actual - predicted) ** 2) / (np.sum((actual - actual.mean()) ** 2) + 1e-9)

    # Coverage: % of actuals within prediction interval
    in_interval = ((actual >= merged["yhat_lower"].values) & (actual <= merged["yhat_upper"].values))
    coverage = in_interval.mean() * 100

    return {
        "MAE": round(mae, 2),
        "MAPE": round(mape, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "Interval Coverage %": round(coverage, 1),
        "Test Samples": len(merged),
    }


def make_erp_holidays(start, end) -> pd.DataFrame:
    """Create ERP-specific event dates (fiscal year ends, quarter close, etc.)."""
    events = []
    for year in range(start.year, end.year + 1):
        events.extend([
            {"holiday": "fiscal_year_end", "ds": f"{year}-12-31"},
            {"holiday": "q1_close", "ds": f"{year}-03-31"},
            {"holiday": "q2_close", "ds": f"{year}-06-30"},
            {"holiday": "q3_close", "ds": f"{year}-09-30"},
            {"holiday": "budget_season", "ds": f"{year}-10-01"},
        ])
    df = pd.DataFrame(events)
    df["ds"] = pd.to_datetime(df["ds"])
    df["lower_window"] = -3
    df["upper_window"] = 3
    return df[(df["ds"] >= start) & (df["ds"] <= end)].reset_index(drop=True)
