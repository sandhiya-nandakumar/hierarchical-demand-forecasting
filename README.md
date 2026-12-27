# Hierarchical Demand Forecasting with Drift Monitoring

A complete local retail forecasting platform for SKU-store demand. It combines reproducible data engineering, five forecasting approaches, bottom-up hierarchy reconciliation, MAE/RMSE/WAPE evaluation, two independent monitoring systems, inventory planning, MLflow tracking, and a six-page Streamlit dashboard.

## Business problem

Retail planners need accurate forecasts at SKU-store level and coherent totals for stores, regions, and the company. They also need to detect changing demand distributions and separate those changes from later forecast accuracy degradation.

## Architecture

```text
CSV or synthetic generator
          |
          v
Raw validation -> daily completion -> outlier handling
          |
          v
Feature engineering (time-safe lags and rolling values)
          |
          v
Chronological holdout -> five model candidates -> leaderboard
          |
          v
SKU-store forecasts -> bottom-up store -> region -> company
          |
    +-----+------+----------------+
    v            v                v
Parquet/DuckDB  Inventory      PSI/KS drift
    +            +                +
    +-----------MLflow + Streamlit dashboard
```

## Technology

Python, Pandas, NumPy, StatsForecast, scikit-learn, SciPy, DuckDB, Parquet, MLflow, Streamlit, Plotly, and Pytest.

## Forecasting methodology

The pipeline compares:

1. Naive
2. Seasonal Naive
3. AutoETS
4. AutoARIMA
5. Random Forest

Selection uses a chronological holdout and WAPE by default. No random time-series split is used. Rolling-holdout support is included in the forecasting module.

## Hierarchy

Forecasts are generated at the lowest level:

```text
SKU x Store -> Store -> Region -> Company
```

Every parent is the sum of its children. Reconciliation validation is persisted to `data/processed/reconciliation_validation.csv`.

## Data drift vs forecast degradation

Data drift uses PSI and a two-sample Kolmogorov-Smirnov test across sales, price, promotion, inventory, and engineered features. It answers whether incoming distributions changed.

Forecast-performance monitoring separately compares predictions with subsequent actuals using rolling MAE, RMSE, and WAPE. A performance alert means accuracy is worsening; it is never combined with a data-drift PSI score.

## Inventory assumptions

The current model assumes daily normal lead-time demand, uses a configurable z-score from the service level, and applies variability across the forecast horizon:

- Lead-time demand = average daily forecast x lead time
- Safety stock = z x forecast variability x sqrt(lead time)
- Reorder point = lead-time demand + safety stock
- Replenishment = max(0, reorder point - on-hand inventory)

On-hand inventory defaults to zero and can be changed in the inventory module or future dashboard controls. Missing history or missing inventory is handled safely.

## Installation

Python 3.11 is recommended on Windows.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Exact commands

```powershell
# Generate 210 days of reproducible synthetic demand
python -m src.generate_data --days 210 --seed 7

# Run the complete pipeline
python -m src.run_pipeline --horizon 14 --lead-time 7 --service-level 0.95

# Run tests
python -m pytest

# Launch Streamlit
streamlit run src/dashboard.py

# Launch local MLflow UI
python -m mlflow ui --backend-store-uri file:./mlruns
```

Open Streamlit at `http://localhost:8501` and MLflow at `http://localhost:5000`.

## Outputs

- `data/raw/demand.csv` and `data/raw/demand.parquet`
- `data/features/demand_features.csv/parquet`
- `data/forecasts/forecasts_*.parquet`
- `data/processed/leaderboard.csv`
- `data/processed/metrics.csv`
- `data/processed/inventory_recommendations.csv`
- `data/processed/feature_drift.csv`
- `data/processed/forecast_performance.csv`
- `data/processed/reconciliation_validation.csv`
- `mlruns/`

## Testing

Tests cover data validation, feature engineering, forecast generation, hierarchy reconciliation, metrics, PSI/KS drift, performance monitoring, inventory, and Parquet/DuckDB storage.

```powershell
python -m pytest
```

## Limitations

- The synthetic dataset is designed for local reproducibility, not real-world SKU economics.
- Statistical confidence intervals are not persisted for every model.
- No external data connectors or cloud services are required.
- MLflow is best-effort: pipeline forecasting continues if tracking is unavailable.

## Development status

The implementation includes persistent model artifacts, local MLflow tracking, a local
DuckDB warehouse, historical drift storage, forecast-versus-actual ingestion, and
six-page Streamlit monitoring. Forecast performance is recorded only for matched
forecast/actual pairs; unmatched future forecasts remain separate and do not produce
fabricated metrics.

## Screenshots

- [Executive Overview](reports/screenshots/01-executive-overview.png)
- [Demand Forecasting](reports/screenshots/02-demand-forecasting.png)
- [Hierarchical Analysis](reports/screenshots/03-hierarchical-analysis.png)
- [Model Comparison](reports/screenshots/04-model-comparison.png)
- [Drift Monitoring](reports/screenshots/05-drift-monitoring.png)
- [Inventory Planning](reports/screenshots/06-inventory-planning.png)
- [MLflow Experiment](reports/screenshots/07-mlflow-experiment.png)

See `docs/ARCHITECTURE.md` and `docs/METHODOLOGY.md` for technical details.
