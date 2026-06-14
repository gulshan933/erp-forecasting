"""
XGBoost Forecasting Model for ERP Sales
Feature engineering from date + lag features, trained for multi-step ahead prediction.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings("ignore")


def create_features(df: pd.DataFrame, label_col: str = "y") -> pd.DataFrame:
    """
    Engineer time-series features from a daily sales DataFrame.

    Args:
        df: DataFrame with 'ds' and 'y' columns
        label_col: Target column name

    Returns:
        DataFrame with engineered features
    """
    df = df.copy()
    df = df.sort_values("ds").reset_index(drop=True)

    # Calendar features
    df["dayofweek"]   = df["ds"].dt.dayofweek
    df["dayofmonth"]  = df["ds"].dt.day
    df["dayofyear"]   = df["ds"].dt.dayofyear
    df["weekofyear"]  = df["ds"].dt.isocalendar().week.astype(int)
    df["month"]       = df["ds"].dt.month
    df["quarter"]     = df["ds"].dt.quarter
    df["year"]        = df["ds"].dt.year
    df["is_weekend"]  = (df["ds"].dt.dayofweek >= 5).astype(int)
    df["is_month_end"]   = df["ds"].dt.is_month_end.astype(int)
    df["is_month_start"] = df["ds"].dt.is_month_start.astype(int)
    df["is_quarter_end"] = df["ds"].dt.is_quarter_end.astype(int)
    df["is_year_end"]    = df["ds"].dt.is_year_end.astype(int)

    # Cyclical encoding for month and day-of-week (preserves periodicity)
    df["month_sin"]  = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]  = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"]    = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"]    = np.cos(2 * np.pi * df["dayofweek"] / 7)

    # Lag features (look back at recent sales)
    for lag in [1, 7, 14, 21, 28, 30, 60, 90]:
        df[f"lag_{lag}"] = df[label_col].shift(lag)

    # Rolling statistics
    for window in [7, 14, 30, 60, 90]:
        df[f"rolling_mean_{window}"] = df[label_col].shift(1).rolling(window).mean()
        df[f"rolling_std_{window}"]  = df[label_col].shift(1).rolling(window).std()
        df[f"rolling_max_{window}"]  = df[label_col].shift(1).rolling(window).max()

    # Trend features
    df["days_since_start"] = (df["ds"] - df["ds"].min()).dt.days

    return df


def train_xgboost(
    daily_df: pd.DataFrame,
    forecast_horizon: int = 90,
    test_days: int = 60,
) -> Tuple[object, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Train XGBoost model and generate future forecast.

    Args:
        daily_df: DataFrame with 'ds' and 'y' columns
        forecast_horizon: Days to forecast ahead
        test_days: Days to hold out for evaluation

    Returns:
        (model, test_predictions_df, future_forecast_df, metrics_dict)
    """
    try:
        import xgboost as xgb
    except ImportError:
        raise ImportError("Install xgboost: pip install xgboost")

    df = create_features(daily_df)

    feature_cols = [c for c in df.columns if c not in ["ds", "y", "total_orders", "avg_order_value"]]

    # Drop rows with NaN from lag creation
    df_clean = df.dropna(subset=feature_cols).copy()

    cutoff = df_clean["ds"].max() - pd.Timedelta(days=test_days)
    train = df_clean[df_clean["ds"] <= cutoff]
    test  = df_clean[df_clean["ds"] >  cutoff]

    X_train = train[feature_cols]
    y_train = train["y"]
    X_test  = test[feature_cols]
    y_test  = test["y"]

    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=50,
        eval_metric="rmse",
        verbosity=0,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Test set predictions
    test_preds = model.predict(X_test)
    test_df_out = test[["ds", "y"]].copy()
    test_df_out["yhat"] = test_preds
    test_df_out["yhat"] = test_df_out["yhat"].clip(lower=0)

    # Future forecast (iterative single-step ahead)
    future_forecast = _iterative_forecast(model, df_clean, feature_cols, forecast_horizon)

    # Metrics
    metrics = _compute_metrics(y_test.values, test_preds)

    # Feature importance
    fi = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).head(15)

    metrics["feature_importance"] = fi

    return model, test_df_out, future_forecast, metrics


def _iterative_forecast(model, history_df: pd.DataFrame, feature_cols: List[str], horizon: int) -> pd.DataFrame:
    """Iteratively forecast one day at a time, feeding predictions back as lag features."""
    extended = history_df[["ds", "y"]].copy()
    last_date = extended["ds"].max()

    for step in range(horizon):
        next_date = last_date + pd.Timedelta(days=step + 1)
        new_row = pd.DataFrame({"ds": [next_date], "y": [np.nan]})
        extended = pd.concat([extended, new_row], ignore_index=True)

        featured = create_features(extended)
        last_row = featured.iloc[[-1]][feature_cols]

        pred = model.predict(last_row)[0]
        pred = max(pred, 0)
        extended.at[extended.index[-1], "y"] = pred

    future = extended[extended["ds"] > last_date].copy()
    future = future.rename(columns={"y": "yhat"})
    return future[["ds", "yhat"]]


def _compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict:
    """Compute regression metrics."""
    mae  = np.mean(np.abs(actual - predicted))
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-9))) * 100
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    r2   = 1 - np.sum((actual - predicted) ** 2) / (np.sum((actual - actual.mean()) ** 2) + 1e-9)

    return {
        "MAE": round(mae, 2),
        "MAPE": round(mape, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
    }
