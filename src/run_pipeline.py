"""End-to-end hierarchical forecasting pipeline."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    RAW_DIR, PROCESSED_DIR, FEATURE_DIR, FORECAST_DIR, MONITORING_DIR,
    MLRUNS_DIR, REPORT_DIR, MODEL_DIR, DUCKDB_PATH, PSI_WARNING, PSI_CRITICAL,
)
from src.data.validation import validate_sales, complete_daily_series, remove_sales_outliers
from src.features.engineer import engineer_features
from src.forecasting.models import (
    naive_forecast, seasonal_naive_forecast, random_forest_forecast,
    statistical_forecasts, rolling_origin_evaluate,
)
from src.hierarchy.reconcile import reconcile_bottom_up, validate_reconciliation
from src.inventory.calculate import calculate_inventory
from src.drift import monitor_drift, monitor_feature_drift
from src.monitoring.performance import (
    build_forecast_history, ingest_actuals, calculate_forecast_performance,
    build_performance_alert_history,
)
from src.mlflow_tracking import log_run
from src.storage.warehouse import write_parquet, rebuild_warehouse
from src.forecasting.persistence import (
    save_model_artifact, train_random_forest_artifact,
    train_statsmodels_artifact,
)

RAW = RAW_DIR / "demand.csv"
OUT = PROCESSED_DIR


def wape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual).sum()
    return float(np.abs(actual - predicted).sum() / denominator) if denominator else 0.0


def choose_and_forecast(df, horizon, rolling_windows=3, selection_metric="wape"):
    data = df.copy()
    data["unique_id"] = data["store"] + "__" + data["sku"]
    leaderboard, evaluation = rolling_origin_evaluate(
        data, horizon, rolling_windows, selection_metric
    )
    if leaderboard.empty:
        fallback = seasonal_naive_forecast(data, horizon)
        return fallback.rename(columns={"forecast": "forecast"}), "SeasonalNaive", {}, leaderboard

    best = leaderboard.iloc[0]["model"]
    candidates = {
        "Naive": naive_forecast(data, horizon),
        "SeasonalNaive": seasonal_naive_forecast(data, horizon),
        "RandomForest": random_forest_forecast(data, horizon),
    }
    candidates.update(statistical_forecasts(data, horizon))
    bottom = candidates.get(best)
    if bottom is None:
        bottom = seasonal_naive_forecast(data, horizon)
        best = "SeasonalNaive"
    bottom = bottom.rename(columns={"forecast": "forecast"})
    return bottom, best, evaluation, leaderboard


def build_hierarchy(bottom, mapping):
    return reconcile_bottom_up(bottom, mapping)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--lead-time", type=int, default=7)
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--rolling-windows", type=int, default=3)
    parser.add_argument("--selection-metric", choices=["mae", "rmse", "wape"], default="wape")
    args = parser.parse_args()
    if args.horizon < 1 or args.rolling_windows < 1:
        raise SystemExit("Invalid horizon or rolling windows")
    if args.lead_time < 0 or not 0 < args.service_level < 1:
        raise SystemExit("Invalid lead time or service level")
    if not RAW.exists():
        raise SystemExit("Dataset not found. Run: python -m src.generate_data --days 210")

    for directory in (RAW_DIR, OUT, FEATURE_DIR, FORECAST_DIR, MONITORING_DIR,
                      MLRUNS_DIR, REPORT_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW, parse_dates=["ds"])
    clean = validate_sales(raw)
    clean = complete_daily_series(clean)
    clean = remove_sales_outliers(clean)

    write_parquet(clean, RAW_DIR / "demand.parquet")
    clean.to_csv(RAW_DIR / "demand.csv", index=False)

    featured = engineer_features(clean)
    write_parquet(featured, FEATURE_DIR / "demand_features.parquet")
    featured.to_csv(FEATURE_DIR / "demand_features.csv", index=False)

    bottom, best_model, evaluation, leaderboard = choose_and_forecast(
        clean, args.horizon, args.rolling_windows, args.selection_metric
    )
    mapping = clean[["store", "sku", "region"]].assign(
        unique_id=clean["store"] + "__" + clean["sku"]
    ).drop_duplicates()
    mapping = mapping[["unique_id", "region", "store", "sku"]]
    hierarchy = build_hierarchy(bottom, mapping)

    write_parquet(bottom, FORECAST_DIR / "forecasts_bottom_level.parquet")
    write_parquet(hierarchy, FORECAST_DIR / "forecasts_hierarchy.parquet")
    bottom.to_csv(OUT / "forecasts_bottom_level.csv", index=False)
    hierarchy.to_csv(OUT / "forecasts_hierarchy.csv", index=False)

    reconciliation = validate_reconciliation(hierarchy)
    reconciliation.to_csv(OUT / "reconciliation_validation.csv", index=False)

    if leaderboard.empty:
        leaderboard = pd.DataFrame([{
            "model": best_model, "mae": np.nan, "rmse": np.nan, "wape": np.nan, "window": "insufficient"
        }])
    if "rank" in leaderboard:
        leaderboard = leaderboard.drop(columns=["rank"])
    leaderboard.insert(0, "rank", np.arange(1, len(leaderboard) + 1))
    leaderboard.to_csv(OUT / "leaderboard.csv", index=False)
    write_parquet(leaderboard, OUT / "leaderboard.parquet")
    if evaluation:
        window_results = evaluation.get("window_results", pd.DataFrame())
        window_results.to_csv(OUT / "rolling_origin_results.csv", index=False)
        if "forecast_origin" in window_results:
            window_results.to_parquet(OUT / "rolling_origin_results.parquet", index=False)

    rf_artifact = train_random_forest_artifact(clean)
    save_model_artifact(
        rf_artifact,
        MODEL_DIR / "random_forest.joblib",
        {
            "model_name": "RandomForest",
            "training_start": str(clean["ds"].min().date()),
            "training_end": str(clean["ds"].max().date()),
            "features": rf_artifact["features"],
            "parameters": {"n_estimators": 100, "random_state": 7, "n_jobs": -1},
            "forecast_horizon": args.horizon,
            "evaluation_metrics": leaderboard[
                leaderboard["model"] == "RandomForest"
            ].to_dict("records"),
        },
    )
    for stats_model_name in ("AutoETS", "AutoARIMA"):
        stats_artifact = train_statsmodels_artifact(clean, stats_model_name)
        save_model_artifact(
            stats_artifact,
            MODEL_DIR / f"{stats_model_name.lower()}.joblib",
            {
                "model_name": stats_model_name,
                "training_start": str(clean["ds"].min().date()),
                "training_end": str(clean["ds"].max().date()),
                "features": ["y", "ds"],
                "parameters": (
                    {"trend": "add", "seasonal": "add", "seasonal_periods": 7}
                    if stats_model_name == "AutoETS"
                    else {"order": [1, 1, 1]}
                ),
                "forecast_horizon": args.horizon,
                "evaluation_metrics": leaderboard[
                    leaderboard["model"] == stats_model_name
                ].to_dict("records"),
            },
        )
    selected_metadata = {
        "model_name": best_model,
        "training_start": str(clean["ds"].min().date()),
        "training_end": str(clean["ds"].max().date()),
        "features": ["y", "ds"],
        "parameters": {},
        "forecast_horizon": args.horizon,
        "evaluation_metrics": leaderboard[
            leaderboard["model"] == best_model
        ].to_dict("records"),
    }
    (MODEL_DIR / "selected_model.metadata.json").write_text(
        json.dumps(selected_metadata, indent=2), encoding="utf-8"
    )
    selected = leaderboard.iloc[0]
    metrics = {
        "selected_model": best_model,
        "holdout_mae": float(selected["mae"]),
        "holdout_rmse": float(selected["rmse"]),
        "holdout_wape": float(selected["wape"]),
        "horizon_days": args.horizon,
        "training_start": str(clean["ds"].min().date()),
        "training_end": str(clean["ds"].max().date()),
    }
    pd.DataFrame([metrics]).to_csv(OUT / "metrics.csv", index=False)
    write_parquet(pd.DataFrame([metrics]), OUT / "metrics.parquet")

    inventory = calculate_inventory(
        hierarchy, lead_time_days=args.lead_time, service_level=args.service_level
    )
    write_parquet(inventory, MONITORING_DIR / "inventory_recommendations.parquet")
    inventory.to_csv(OUT / "inventory_recommendations.csv", index=False)

    max_date = clean["ds"].max()
    current_start = max_date - pd.Timedelta(days=27)
    reference_start = current_start - pd.Timedelta(days=28)
    reference = clean[(clean["ds"] >= reference_start) & (clean["ds"] < current_start)]
    current = clean[clean["ds"] >= current_start]
    feature_drift = monitor_feature_drift(
        reference, current,
        [column for column in ("y", "price", "promotion", "inventory") if column in clean],
        PSI_WARNING, PSI_CRITICAL,
    )
    write_parquet(feature_drift, MONITORING_DIR / "feature_drift.parquet")
    feature_drift.to_csv(OUT / "feature_drift.csv", index=False)

    data_drift = monitor_drift(reference["y"], current["y"], PSI_WARNING, 0.01)
    data_drift.update({"reference_start": str(reference_start.date()), "current_start": str(current_start.date())})
    with (OUT / "drift_report.json").open("w", encoding="utf-8") as handle:
        json.dump(data_drift, handle, indent=2)

    run_timestamp = str(pd.Timestamp.now(tz="UTC").tz_localize(None))
    drift_history = feature_drift.copy()
    drift_history["run_timestamp"] = run_timestamp
    drift_history["reference_start"] = str(reference_start.date())
    drift_history["reference_end"] = str((current_start - pd.Timedelta(days=1)).date())
    drift_history["current_start"] = str(current_start.date())
    drift_history["current_end"] = str(max_date.date())
    drift_history_path = OUT / "drift_history.csv"
    if drift_history_path.exists():
        previous_drift = pd.read_csv(drift_history_path)
        drift_history = pd.concat([previous_drift, drift_history], ignore_index=True)
    drift_history.to_csv(drift_history_path, index=False)
    write_parquet(drift_history, MONITORING_DIR / "drift_history.parquet")

    forecast_origin = pd.Timestamp(clean["ds"].max())
    forecast_history = build_forecast_history(bottom, best_model, forecast_origin)
    forecast_history = ingest_actuals(
        forecast_history,
        clean[["store", "sku", "ds", "y"]].assign(
            unique_id=clean["store"].astype(str) + "__" + clean["sku"].astype(str)
        ),
    )
    forecast_history["forecast_origin"] = pd.to_datetime(
        forecast_history["forecast_origin"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    forecast_history["target_date"] = pd.to_datetime(
        forecast_history["target_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    performance = calculate_forecast_performance(forecast_history, window=28)
    performance.to_csv(OUT / "forecast_performance.csv", index=False)
    write_parquet(performance, MONITORING_DIR / "forecast_performance.parquet")
    forecast_history_path = OUT / "forecast_history.csv"
    if forecast_history_path.exists():
        previous_forecasts = pd.read_csv(forecast_history_path)
        forecast_history = pd.concat([previous_forecasts, forecast_history], ignore_index=True)
        forecast_history = forecast_history.drop_duplicates(
            ["forecast_origin", "target_date", "unique_id", "model"],
            keep="last",
        )
    forecast_history.to_csv(forecast_history_path, index=False)
    write_parquet(forecast_history, FORECAST_DIR / "forecast_history.parquet")

    alert_history = build_performance_alert_history(performance)
    alert_history.to_csv(OUT / "forecast_performance_alerts.csv", index=False)
    write_parquet(alert_history, MONITORING_DIR / "forecast_performance_alerts.parquet")

    datasets = {
        "raw_demand": RAW_DIR / "demand.parquet",
        "engineered_features": FEATURE_DIR / "demand_features.parquet",
        "bottom_forecasts": FORECAST_DIR / "forecasts_bottom_level.parquet",
        "hierarchy_forecasts": FORECAST_DIR / "forecasts_hierarchy.parquet",
        "inventory_recommendations": MONITORING_DIR / "inventory_recommendations.parquet",
        "feature_drift": MONITORING_DIR / "feature_drift.parquet",
        "drift_history": MONITORING_DIR / "drift_history.parquet",
        "forecast_history": FORECAST_DIR / "forecast_history.parquet",
        "forecast_performance": MONITORING_DIR / "forecast_performance.parquet",
        "forecast_performance_alerts": MONITORING_DIR / "forecast_performance_alerts.parquet",
        "leaderboard": OUT / "leaderboard.parquet",
        "metrics": OUT / "metrics.parquet",
    }
    rebuild_warehouse(DUCKDB_PATH, datasets)

    run_id = log_run(
        leaderboard, args.horizon, clean["ds"].min(), clean["ds"].max(), len(clean),
        model_dir=MODEL_DIR,
        rolling_results=OUT / "rolling_origin_results.parquet",
    )
    metrics["mlflow_run_id"] = run_id
    pd.DataFrame([metrics]).to_csv(OUT / "metrics.csv", index=False)
    write_parquet(pd.DataFrame([metrics]), OUT / "metrics.parquet")
    rebuild_warehouse(DUCKDB_PATH, datasets)

    print(f"Selected model: {best_model}")
    print(f"Leaderboard: {leaderboard[['model', 'mae', 'rmse', 'wape']].to_dict('records')}")
    print(f"Reconciliation valid: {bool(reconciliation.drop(columns='ds').all().all())}")
    print(f"Feature drift alerts: {int(feature_drift['severity'].ne('OK').sum())}")
    print(f"Saved outputs under {OUT}")


if __name__ == "__main__":
    main()
