"""Safe local model serialization and metadata helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


def _validate_artifact_path(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() not in {".joblib", ".pkl"}:
        raise ValueError("model artifacts must use a .joblib or .pkl extension")
    return path


def save_model_artifact(model: Any, path: str | Path, metadata: dict) -> Path:
    """Serialize a trusted in-process fitted model with accompanying metadata."""
    path = _validate_artifact_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    metadata_path = path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_model_artifact(path: str | Path) -> tuple[Any, dict]:
    """Load a local model artifact only after extension and metadata validation."""
    path = _validate_artifact_path(path)
    if not path.exists():
        raise FileNotFoundError(f"model artifact does not exist: {path}")
    metadata_path = path.with_suffix(".metadata.json")
    if not metadata_path.exists():
        raise ValueError("model metadata is missing; refusing to load the artifact")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = joblib.load(path)
    return model, metadata


def train_random_forest_artifact(history: pd.DataFrame) -> dict:
    """Train per-series Random Forests for persistent inference."""
    from sklearn.ensemble import RandomForestRegressor

    history = history.copy()
    history["unique_id"] = history["store"].astype(str) + "__" + history["sku"].astype(str)
    fitted = {}
    features = ["lag_1", "lag_7", "rolling_7", "dow"]
    for unique_id, group in history.groupby("unique_id"):
        group = group.sort_values("ds").copy()
        if len(group) < 14:
            continue
        group["lag_1"] = group["y"].shift(1)
        group["lag_7"] = group["y"].shift(7)
        group["rolling_7"] = group["y"].shift(1).rolling(7, min_periods=1).mean()
        group["dow"] = group["ds"].dt.dayofweek
        train = group.dropna(subset=features + ["y"])
        if train.empty:
            continue
        model = RandomForestRegressor(n_estimators=100, random_state=7, n_jobs=-1)
        model.fit(train[features], train["y"])
        fitted[unique_id] = {
            "model": model,
            "last_values": group["y"].tolist(),
            "last_date": group["ds"].max(),
        }
    return {"features": features, "series": fitted}


def infer_random_forest_artifact(artifact: dict, horizon: int) -> pd.DataFrame:
    """Run recursive inference from a persisted Random Forest bundle."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    features = artifact["features"]
    rows = []
    for unique_id, fitted in artifact["series"].items():
        lag_values = list(fitted["last_values"])
        last_date = pd.Timestamp(fitted["last_date"])
        model = fitted["model"]
        for step in range(1, horizon + 1):
            target_date = last_date + pd.Timedelta(days=step)
            lag1 = lag_values[-1]
            lag7 = lag_values[-7] if len(lag_values) >= 7 else lag1
            rolling = float(sum(lag_values[-7:]) / len(lag_values[-7:]))
            frame = pd.DataFrame(
                [[lag1, lag7, rolling, target_date.dayofweek]],
                columns=features,
            )
            prediction = max(0.0, float(model.predict(frame)[0]))
            rows.append({"unique_id": unique_id, "ds": target_date, "forecast": prediction})
            lag_values.append(prediction)
    return pd.DataFrame(rows)


def train_statsmodels_artifact(history: pd.DataFrame, model_name: str) -> dict:
    """Train a local native Statsmodels bundle for ETS or ARIMA inference."""
    if model_name not in {"AutoETS", "AutoARIMA"}:
        raise ValueError("model_name must be AutoETS or AutoARIMA")
    history = history.copy()
    history["unique_id"] = history["store"].astype(str) + "__" + history["sku"].astype(str)
    fitted = {}
    for unique_id, group in history.groupby("unique_id"):
        values = group.sort_values("ds")["y"].astype(float).to_numpy()
        if len(values) < 14:
            continue
        try:
            if model_name == "AutoETS":
                from statsmodels.tsa.holtwinters import ExponentialSmoothing
                model = ExponentialSmoothing(
                    values, trend="add", seasonal="add", seasonal_periods=7
                ).fit(optimized=True)
            else:
                from statsmodels.tsa.arima.model import ARIMA
                model = ARIMA(values, order=(1, 1, 1)).fit()
            fitted[unique_id] = {
                "model": model,
                "last_date": group["ds"].max(),
            }
        except Exception:
            continue
    return {"model_name": model_name, "series": fitted}


def infer_statsmodels_artifact(artifact: dict, horizon: int) -> pd.DataFrame:
    """Forecast from a persisted native ETS or ARIMA bundle."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    rows = []
    for unique_id, fitted in artifact["series"].items():
        predictions = fitted["model"].forecast(horizon)
        last_date = pd.Timestamp(fitted["last_date"])
        for step, prediction in enumerate(predictions, start=1):
            rows.append({
                "unique_id": unique_id,
                "ds": last_date + pd.Timedelta(days=step),
                "forecast": max(0.0, float(prediction)),
            })
    return pd.DataFrame(rows)
