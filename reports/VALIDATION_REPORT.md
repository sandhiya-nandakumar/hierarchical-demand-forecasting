# Final Validation Report

## Development phase update

Date: 2026-12-25

The implementation phase added:

- Genuine rolling-origin evaluation with two verified origins in the live pipeline.
- Random Forest joblib serialization and metadata.
- Local MLflow experiment creation and artifact logging.
- Persistent DuckDB warehouse database and analytical views.
- Forecast-history ingestion and matched forecast/actual monitoring.
- Historical drift storage.
- Inventory expected-shortage output.
- Cross-filtered and parameterized Streamlit controls.

Actual test suite result:

```text
26 tests passed
0 failed
0 skipped
```

Final successful end-to-end pipeline run:

- Run ID: `f942695b65854df7a83f68140f0ffd2c`
- Selected model: `AutoETS`
- MAE: `4.710662174016816`
- RMSE: `6.548918646721969`
- WAPE: `0.14114343592559747`
- Horizon: `14`
- DuckDB: `data/warehouse/demand_forecasting.duckdb`
- Inventory rows: `32`
- Drift history rows: `20`
- Forecast history rows: `896`
- Native model artifacts: `autoets.joblib`, `autoarima.joblib`, `random_forest.joblib`

Live pipeline model ranking with two rolling origins:

| Rank | Model | MAE | RMSE | WAPE |
|---:|---|---:|---:|---:|
| 1 | AutoETS | 4.8004 | 6.6963 | 0.13996 |
| 2 | RandomForest | 4.9240 | 6.8154 | 0.14355 |
| 3 | AutoARIMA | 6.4271 | 8.3751 | 0.18735 |
| 4 | SeasonalNaive | 6.4271 | 8.3751 | 0.18735 |
| 5 | Naive | 9.4252 | 12.0708 | 0.27457 |

The live pipeline created MLflow run `7dbe6b781e0f4032aa02bbf66974387d`,
the DuckDB database `data/warehouse/demand_forecasting.duckdb`, model artifacts
under `data/models/`, and genuine dashboard screenshots under
`reports/screenshots/`.

## Validation date

2026-12-22

## Completed features

- Reproducible synthetic data generation: 210 days, 32 SKU-store series.
- Raw validation, continuous daily panel construction, outlier handling, and Parquet persistence.
- Calendar and target-safe lag/rolling feature engineering.
- Five model candidates: Naive, Seasonal Naive, AutoETS, AutoARIMA, and Random Forest.
- Chronological holdout model selection using MAE, RMSE, and WAPE.
- Bottom-up reconciliation: SKU-store -> store -> region -> company.
- Data drift monitoring with PSI and KS tests.
- Separate rolling forecast-performance monitoring.
- Inventory safety stock, reorder point, replenishment, and coverage calculations.
- Six-page Streamlit dashboard.
- Local DuckDB and Parquet analytical storage.
- MLflow integration code with a best-effort fallback.

## Test results

Command:

```powershell
.\\.venv\\Scripts\\python.exe -m pytest
```

Result: **15 tests passed**.

## Pipeline results

The 14-day pipeline selected **AutoETS** using the chronological holdout.

| Rank | Model | MAE | RMSE | WAPE |
|---:|---|---:|---:|---:|
| 1 | AutoETS | 4.7107 | 6.5489 | 0.1411 |
| 2 | RandomForest | 4.8139 | 6.7976 | 0.1442 |
| 3 | SeasonalNaive | 6.2634 | 8.1088 | 0.1877 |
| 4 | AutoARIMA | 6.2634 | 8.1088 | 0.1877 |
| 5 | Naive | 8.9598 | 11.4131 | 0.2685 |

## Reconciliation

All 14 forecast dates passed company-to-region, company-to-store, and company-to-bottom-level checks.

## Drift

Sales and inventory were warning-level drift signals. Price and promotion remained stable.

## Dashboard

The Streamlit server started successfully and `/_stcore/health` returned `ok` on `http://127.0.0.1:8501`.

## Known limitations

- MLflow package tracking code is present and gracefully falls back when MLflow is unavailable. The local MLflow runtime was not installed in the validation environment.
- StatsForecast was unavailable for the full panel in this NumPy/Pandas environment, so AutoETS and AutoARIMA used tested statsmodels fallbacks for the final leaderboard.
- Confidence intervals are not available for every model.
- The dashboard and outputs use a reproducible synthetic dataset; no screenshot artifact was captured during validation.

## Exact commands

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.generate_data --days 210
python -m src.run_pipeline --horizon 14
python -m pytest
streamlit run src/dashboard.py
python -m mlflow ui --backend-store-uri file:./mlruns
```
