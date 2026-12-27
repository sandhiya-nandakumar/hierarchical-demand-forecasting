"""Forecast performance monitoring, separate from data drift."""
import numpy as np
import pandas as pd
from src.evaluation.metrics import calculate_metrics


def build_forecast_history(forecasts: pd.DataFrame, model: str,
                           forecast_origin: pd.Timestamp) -> pd.DataFrame:
    """Convert future forecasts into a dated, series-aware prediction history."""
    if forecasts.empty:
        return pd.DataFrame(columns=[
            "forecast_origin", "target_date", "unique_id", "model",
            "predicted_demand", "actual_demand", "matched",
        ])
    required = {"unique_id", "ds", "forecast"}
    missing = required.difference(forecasts.columns)
    if missing:
        raise ValueError(f"missing forecast history columns: {sorted(missing)}")
    frame = forecasts[["unique_id", "ds", "forecast"]].copy()
    frame["forecast_origin"] = pd.Timestamp(forecast_origin)
    frame["target_date"] = pd.to_datetime(frame["ds"])
    frame["unique_id"] = frame["unique_id"].astype(str)
    frame["model"] = str(model)
    frame["predicted_demand"] = frame["forecast"].astype(float)
    frame["actual_demand"] = np.nan
    frame["matched"] = False
    return frame[[
        "forecast_origin", "target_date", "unique_id", "model",
        "predicted_demand", "actual_demand", "matched",
    ]]


def ingest_actuals(forecast_history: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Match subsequent observations to future forecasts by series and target date."""
    if forecast_history.empty:
        return forecast_history
    if actuals.empty:
        return forecast_history.copy()
    required_forecast = {"target_date", "unique_id"}
    required_actual = {"ds", "y"}
    if not required_forecast.issubset(forecast_history.columns):
        raise ValueError("forecast history is missing target_date or unique_id")
    if not required_actual.issubset(actuals.columns):
        raise ValueError("actual data is missing ds or y")
    actual_frame = actuals.copy()
    actual_frame["target_date"] = pd.to_datetime(actual_frame["ds"])
    if "unique_id" not in actual_frame:
        if "store" not in actual_frame or "sku" not in actual_frame:
            raise ValueError("actual data is missing unique_id or store/SKU identifiers")
        actual_frame["unique_id"] = (
            actual_frame["store"].astype(str) + "__" + actual_frame["sku"].astype(str)
        )
    actual_frame["unique_id"] = actual_frame["unique_id"].astype(str)
    actual_values = actual_frame[["target_date", "unique_id", "y"]].rename(
        columns={"y": "actual_demand"}
    )
    out = forecast_history.copy()
    out["target_date"] = pd.to_datetime(out["target_date"])
    out = out.drop(columns=["actual_demand", "matched"], errors="ignore")
    out = out.merge(actual_values, on=["target_date", "unique_id"], how="left")
    out["actual_demand"] = pd.to_numeric(out["actual_demand"], errors="coerce")
    out["matched"] = out["actual_demand"].notna()
    return out


def calculate_forecast_performance(forecast_history: pd.DataFrame,
                                   window: int = 28,
                                   degradation_threshold: float = 0.15) -> pd.DataFrame:
    """Calculate rolling metrics from matched forecast/actual pairs only."""
    if window < 1:
        raise ValueError("window must be positive")
    if not 0 <= degradation_threshold:
        raise ValueError("degradation_threshold cannot be negative")
    if forecast_history.empty:
        return pd.DataFrame(columns=[
            "target_date", "mae", "rmse", "wape", "observations",
            "degradation_alert",
        ])
    frame = forecast_history.copy()
    for column in ("target_date", "actual_demand", "predicted_demand"):
        if column not in frame:
            raise ValueError(f"missing forecast performance column: {column}")
    frame = frame.dropna(subset=["actual_demand", "predicted_demand"]).copy()
    if frame.empty:
        return pd.DataFrame(columns=[
            "target_date", "mae", "rmse", "wape", "observations",
            "degradation_alert",
        ])
    frame = frame.sort_values("target_date")
    records = []
    baseline = None
    for target_date, daily in frame.groupby("target_date", sort=True):
        prior_dates = frame[
            frame["target_date"] <= target_date
        ].copy().tail(window)
        metric = calculate_metrics(
            prior_dates["actual_demand"], prior_dates["predicted_demand"]
        )
        observations = len(prior_dates)
        alert = False
        if observations >= window:
            if baseline is None:
                baseline = metric["wape"]
            alert = (
                baseline > 0
                and metric["wape"] > baseline * (1 + degradation_threshold)
            )
        records.append({
            "target_date": target_date,
            **metric,
            "observations": observations,
            "degradation_alert": bool(alert),
        })
    return pd.DataFrame(records)


def build_performance_alert_history(performance: pd.DataFrame,
                                    alert_threshold: float = 0.15,
                                    resolution_window: int = 1) -> pd.DataFrame:
    """Build active/resolved dated alerts from degradation observations."""
    del alert_threshold
    del resolution_window
    if performance.empty or "degradation_alert" not in performance:
        return pd.DataFrame(columns=[
            "alert_date", "status", "wape", "observations",
            "degradation_alert",
        ])
    active = False
    alerts = []
    for _, row in performance.sort_values("target_date").iterrows():
        flagged = bool(row["degradation_alert"])
        if flagged and not active:
            alerts.append({
                "alert_date": row["target_date"],
                "status": "active",
                "wape": row["wape"],
                "observations": row["observations"],
                "degradation_alert": True,
            })
        elif active and not flagged:
            if alerts:
                alerts[-1]["resolved_date"] = row["target_date"]
                alerts[-1]["status"] = "resolved"
        active = flagged
    return pd.DataFrame(alerts)


def rolling_forecast_performance(actual: pd.Series, forecast: pd.Series, window: int = 28,
                                 degradation_threshold: float = 0.15) -> pd.DataFrame:
    if window < 1:
        raise ValueError("window must be positive")
    frame = pd.DataFrame({"actual": actual.astype(float), "forecast": forecast.astype(float)}).dropna()
    if frame.empty:
        return pd.DataFrame(columns=["mae", "rmse", "wape", "degradation_alert"])
    records = []
    baseline = None
    for i in range(len(frame)):
        start = max(0, i - window + 1)
        subset = frame.iloc[start:i + 1]
        metric = calculate_metrics(subset["actual"], subset["forecast"])
        if baseline is None:
            baseline = metric["wape"]
        recent_vs_baseline = (
            baseline == 0 and metric["wape"] > 0
        ) or (
            baseline > 0 and metric["wape"] > baseline * (1 + degradation_threshold)
        )
        records.append({**metric, "degradation_alert": bool(recent_vs_baseline)})
    return pd.DataFrame(records)
