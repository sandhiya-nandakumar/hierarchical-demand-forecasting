# Technical methodology

## Validation

The pipeline validates required fields, coerces dates and numeric demand, removes duplicates, rejects negative demand, fills missing daily observations, and caps outliers per SKU-store using an IQR rule.

## Forecast backtesting

The pipeline reserves the final horizon as a holdout. It evaluates candidates in chronological order and selects the smallest WAPE, with MAE and RMSE also reported. Features derived from past observations only are shifted before rolling and lag calculations to avoid target leakage.

## Reconciliation

Let each bottom-level series be \(y_{sku,store,t}\). Store totals sum across SKU; region totals sum across stores; company total sums across regions. Bottom-up reconciliation guarantees coherence because each level is derived from the same lowest-level forecasts.

## Drift

PSI divides the reference distribution into quantile bins and measures changes in bin proportions. The KS test compares empirical distributions. PSI warning and critical levels and the KS p-value threshold are configurable. Data drift and forecast degradation remain separate.

## Inventory

Safety stock follows \(z_\alpha\sigma\sqrt{L}\), where \(\sigma\) is observed forecast variability and \(L\) is lead time. Reorder point is lead-time demand plus safety stock. Replenishment is the positive difference between reorder point and on-hand inventory.

## Rolling-origin evaluation

Rolling-origin evaluation uses expanding training windows and fixed horizons. Every
origin trains on observations available only at or before that origin and evaluates
only the subsequent horizon. Window metrics are aggregated by model; the configurable
selection metric is normally WAPE.

## Model persistence and experiment tracking

Random Forest bundles are serialized with joblib and metadata records contain the
training range, feature names, parameters, horizon, and evaluation metrics. MLflow
uses local file tracking and remains best-effort for core pipeline execution.

## Forecast performance workflow

Future forecasts include a forecast origin, target date, series identifier, model,
and predicted demand. Later observations are ingested only by matching series and
target date. Rolling MAE, RMSE, and WAPE are calculated from matched pairs only.
