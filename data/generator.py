"""
ERP Sales Data Generator
Simulates realistic ERP transaction data with seasonality, trends, and noise.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

REGIONS = ["North", "South", "East", "West", "Central"]
PRODUCTS = {
    "ERP-License": (5000, 50000),
    "Cloud-Subscription": (500, 5000),
    "Implementation-Service": (10000, 100000),
    "Support-Package": (1000, 8000),
    "Training-Module": (200, 2000),
    "Hardware-Bundle": (3000, 30000),
}
SALESPERSONS = [f"Agent_{i:02d}" for i in range(1, 16)]


def generate_erp_sales(
    start_date: str = "2021-01-01",
    end_date: str = "2024-12-31",
    n_records: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic ERP sales transaction data.

    Args:
        start_date: Start of the data range
        end_date: End of the data range
        n_records: Number of transaction records
        seed: Random seed for reproducibility

    Returns:
        DataFrame with ERP sales transactions
    """
    np.random.seed(seed)
    random.seed(seed)

    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    total_days = (end - start).days

    # Generate random dates with realistic business-day weighting
    dates = []
    for _ in range(n_records):
        rand_days = np.random.randint(0, total_days)
        date = start + timedelta(days=int(rand_days))
        # Shift weekends to Friday (simulate business days)
        if date.weekday() == 5:
            date -= timedelta(days=1)
        elif date.weekday() == 6:
            date -= timedelta(days=2)
        dates.append(date)

    dates = sorted(dates)

    products = random.choices(list(PRODUCTS.keys()), k=n_records)
    regions = random.choices(REGIONS, k=n_records)
    salespersons = random.choices(SALESPERSONS, k=n_records)

    # Revenue with seasonality + trend + noise
    revenues = []
    for i, (date, product) in enumerate(zip(dates, products)):
        base_min, base_max = PRODUCTS[product]
        base_rev = np.random.uniform(base_min, base_max)

        # Year-over-year growth trend (~15% annual)
        year_fraction = (date - start).days / 365.0
        trend_multiplier = 1 + (0.15 * year_fraction)

        # Q4 seasonality boost (ERP spending peaks end of year)
        month = date.month
        if month in [10, 11, 12]:
            seasonal = 1.35
        elif month in [1, 2]:
            seasonal = 0.80
        elif month in [7, 8]:
            seasonal = 0.90
        else:
            seasonal = 1.0

        # Region multiplier
        region_mult = {
            "North": 1.10,
            "South": 0.95,
            "East": 1.05,
            "West": 1.20,
            "Central": 1.00,
        }[regions[i]]

        # Random noise
        noise = np.random.normal(1.0, 0.12)

        revenue = base_rev * trend_multiplier * seasonal * region_mult * noise
        revenues.append(max(revenue, 100))  # floor at 100

    quantities = [max(1, int(np.random.exponential(2))) for _ in range(n_records)]

    df = pd.DataFrame(
        {
            "date": dates,
            "product": products,
            "region": regions,
            "salesperson": salespersons,
            "quantity": quantities,
            "revenue": [round(r, 2) for r in revenues],
            "discount_pct": [round(np.random.uniform(0, 0.25), 2) for _ in range(n_records)],
            "order_id": [f"ORD-{100000 + i}" for i in range(n_records)],
        }
    )

    df["net_revenue"] = df["revenue"] * (1 - df["discount_pct"])
    df["net_revenue"] = df["net_revenue"].round(2)
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["week"] = df["date"].dt.isocalendar().week.astype(int)

    return df


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions to daily totals for time-series forecasting."""
    daily = (
        df.groupby("date")
        .agg(
            total_revenue=("net_revenue", "sum"),
            total_orders=("order_id", "count"),
            avg_order_value=("net_revenue", "mean"),
        )
        .reset_index()
    )
    daily = daily.rename(columns={"date": "ds", "total_revenue": "y"})
    daily["ds"] = pd.to_datetime(daily["ds"])
    return daily.sort_values("ds").reset_index(drop=True)


if __name__ == "__main__":
    df = generate_erp_sales()
    print(f"Generated {len(df)} records")
    print(df.head())
    print(f"\nDate range: {df['date'].min()} to {df['date'].max()}")
    print(f"Total revenue: ${df['net_revenue'].sum():,.2f}")
