# X-ERP Sales Forecasting Dashboard

A production-ready, cloud-accessible ERP sales forecasting system built with Python, Prophet, XGBoost, Streamlit, and Plotly.

---

## Project Structure

```
erp_forecasting/
│
├── app.py                      ← Main Streamlit dashboard (entry point)
│
├── data/
│   └── generator.py            ← Synthetic ERP transaction data generator
│
├── models/
│   ├── prophet_model.py        ← Facebook Prophet time-series forecasting
│   └── xgboost_model.py        ← XGBoost with feature engineering
│
├── utils/
│   ├── charts.py               ← All Plotly visualisations
│   └── helpers.py              ← KPI computation, filtering, formatting
│
├── .streamlit/
│   └── config.toml             ← Streamlit theme (dark enterprise look)
│
├── requirements.txt
└── README.md
```

---

## Quick Start (Local)

### 1. Clone / copy the project
```bash
cd erp_forecasting
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note on Prophet:** Prophet requires `pystan` and sometimes `cmdstanpy`.
> If `pip install prophet` fails, try:
> ```bash
> pip install pystan==3.4.0
> pip install prophet
> ```

### 4. Run the dashboard
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## Features

### 📊 Dashboard Tabs

| Tab | What's inside |
|-----|--------------|
| **Forecast** | Main time-series chart · Ensemble predictions · Model metrics |
| **Revenue Analysis** | Region breakdown · Product revenue · Monthly heatmap · Salesperson leaderboard |
| **Performance** | MAE, MAPE, RMSE, R² comparison for both models |
| **Export** | Download transactions, daily aggregates, and forecast CSVs |

### 🔮 Models

**Prophet**
- Multiplicative seasonality for growing revenue trends
- Custom quarterly seasonality (ERP budget cycles)
- US holidays + fiscal year-end effects
- 95% confidence intervals

**XGBoost**
- 40+ engineered features: lag values, rolling stats, calendar cyclicals
- Iterative multi-step ahead forecasting
- Feature importance chart
- Early stopping to prevent overfitting

### 🔍 Filters (Sidebar)
- Region multi-select
- Product line multi-select
- Date range picker
- Forecast horizon: 30 / 60 / 90 / 180 days
- Transaction volume control

---

## Connecting to a Real ERP

Replace the synthetic data generator with a real data source:

### Option A — CSV Export
```python
# In app.py, replace load_data() with:
df = pd.read_csv("your_erp_export.csv", parse_dates=["date"])
```

### Option B — REST API (X-ERP / SAP / Oracle)
```python
import requests

def load_from_erp_api(api_url: str, api_key: str) -> pd.DataFrame:
    headers = {"Authorization": f"Bearer {api_key}"}
    resp = requests.get(f"{api_url}/api/v1/sales", headers=headers)
    data = resp.json()
    return pd.DataFrame(data["transactions"])
```

### Option C — Database (PostgreSQL / MySQL)
```python
import sqlalchemy as sa

engine = sa.create_engine("postgresql://user:pass@host:5432/erp_db")
df = pd.read_sql("SELECT * FROM sales_orders WHERE status = 'closed'", engine)
```

**Required column names** (rename your ERP columns to match):

| Your ERP column | Required name |
|----------------|--------------|
| transaction_date | `date` |
| amount_net | `net_revenue` |
| transaction_id | `order_id` |
| sales_region | `region` |
| item_name | `product` |
| rep_name | `salesperson` |
| units | `quantity` |
| discount | `discount_pct` |

---

## Cloud Deployment

### Streamlit Community Cloud (Free)

1. Push this project to a GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set `app.py` as the entry point
5. Deploy — your dashboard is live at `https://yourname-erp-forecasting.streamlit.app`

### Docker

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t erp-forecasting .
docker run -p 8501:8501 erp-forecasting
```

### Railway / Render (one-click)
- Add a `Procfile`: `web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`
- Connect your GitHub repo on Railway or Render, set Python environment, deploy.

---

## Interview Talking Points

1. **Why Prophet?** — Prophet handles ERP-specific seasonality (quarter-close, fiscal year-end, budget cycles) out of the box. Its uncertainty intervals help business users understand forecast confidence.

2. **Why XGBoost alongside Prophet?** — Prophet is purely time-series; XGBoost can incorporate additional features like region, product mix, and salesperson. The ensemble is more robust than either alone.

3. **Why Streamlit?** — Cloud-accessible from any device, no frontend code required, and Plotly charts are fully interactive. Directly aligns with X-ERP's "accessible from any location and device" value proposition.

4. **How would you scale this?** — Move to Apache Airflow for scheduled model retraining, replace SQLite with PostgreSQL, add MLflow for model versioning, and Kubernetes for horizontal scaling.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11 |
| Forecasting | Facebook Prophet, XGBoost |
| Feature Engineering | Pandas, NumPy, scikit-learn |
| Dashboard | Streamlit |
| Charts | Plotly |
| Deployment | Streamlit Cloud / Docker / Railway |
