# Architecture

## Components

- `src/generate_data.py`: deterministic local retail sample generation.
- `src/data`: schema validation, missing-value handling, outlier handling, and continuous daily panels.
- `src/features`: calendar and target-safe lag/rolling features.
- `src/forecasting`: naive, seasonal naive, AutoETS, AutoARIMA, and Random Forest candidates.
- `src/evaluation`: MAE, RMSE, WAPE, and leaderboard construction.
- `src/hierarchy`: bottom-up reconciliation and consistency validation.
- `src/monitoring`: rolling forecast performance monitoring.
- `src/drift.py`: PSI and KS data-drift monitoring.
- `src/inventory`: safety stock and replenishment calculations.
- `src/storage`: Parquet persistence and DuckDB analytical views.
- `src/forecasting/persistence.py`: joblib model serialization and metadata.
- `src/monitoring/performance.py`: matched forecast/actual history and rolling metrics.
- `src/mlflow_tracking.py`: optional local MLflow experiment logging.
- `src/dashboard.py`: six-page Streamlit interface.

## Data flow

Raw data is validated and converted to a continuous panel. Feature data is written to Parquet. Forecast candidates are backtested on chronological holdouts. The selected model produces SKU-store forecasts. Bottom-up aggregation creates store, region, and company rows. Monitoring, inventory, leaderboard, and reconciliation outputs are persisted for the dashboard.
