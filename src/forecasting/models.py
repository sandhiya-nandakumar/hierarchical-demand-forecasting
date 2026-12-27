"""Naive, seasonal, statistical, and machine-learning forecasting models."""
from __future__ import annotations
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from src.evaluation.metrics import calculate_metrics


def naive_forecast(history: pd.DataFrame, horizon: int) -> pd.DataFrame:
    last = history.groupby("unique_id")["y"].last()
    dates = pd.date_range(history["ds"].max() + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.DataFrame([
        {"unique_id": uid, "ds": ds, "forecast": float(last.loc[uid])}
        for uid in last.index for ds in dates
    ])


def seasonal_naive_forecast(history: pd.DataFrame, horizon: int, season_length: int = 7) -> pd.DataFrame:
    rows = []
    dates = pd.date_range(history["ds"].max() + pd.Timedelta(days=1), periods=horizon, freq="D")
    for uid, group in history.groupby("unique_id"):
        values = group.sort_values("ds")["y"].to_numpy(float)
        for i, ds in enumerate(dates):
            index = len(values) - season_length + (i % season_length)
            value = values[index] if 0 <= index < len(values) else values[-1]
            rows.append({"unique_id": uid, "ds": ds, "forecast": float(max(0, value))})
    return pd.DataFrame(rows)


def random_forest_forecast(history: pd.DataFrame, horizon: int) -> pd.DataFrame:
    rows = []
    for uid, group in history.groupby("unique_id"):
        group = group.sort_values("ds").copy()
        if len(group) < 14:
            continue
        group["lag_1"] = group["y"].shift(1)
        group["lag_7"] = group["y"].shift(7)
        group["rolling_7"] = group["y"].shift(1).rolling(7, min_periods=1).mean()
        group["dow"] = group["ds"].dt.dayofweek
        features = ["lag_1", "lag_7", "rolling_7", "dow"]
        train = group.dropna(subset=features + ["y"])
        model = RandomForestRegressor(n_estimators=100, random_state=7, n_jobs=-1)
        model.fit(train[features], train["y"])
        lag_values = group["y"].tolist()
        last_date = group["ds"].max()
        for step in range(1, horizon + 1):
            ds = last_date + pd.Timedelta(days=step)
            lag1 = lag_values[-1]
            lag7 = lag_values[-7] if len(lag_values) >= 7 else lag1
            rolling = float(np.mean(lag_values[-7:]))
            prediction_frame = pd.DataFrame(
                [[lag1, lag7, rolling, ds.dayofweek]], columns=features
            )
            prediction = model.predict(prediction_frame)[0]
            prediction = max(0.0, float(prediction))
            rows.append({"unique_id": uid, "ds": ds, "forecast": prediction})
            lag_values.append(prediction)
    return pd.DataFrame(rows)


def statistical_forecasts(history: pd.DataFrame, horizon: int) -> dict[str, pd.DataFrame]:
    try:
        from statsforecast import StatsForecast
        from statsforecast.models import SeasonalNaive, AutoETS, AutoARIMA
    except Exception:
        return {}

    sf_data = history[["unique_id", "ds", "y"]].copy()
    output = {}
    model_specs = [
        ("AutoETS", AutoETS(season_length=7)),
        ("AutoARIMA", AutoARIMA(season_length=7)),
        ("SeasonalNaive", SeasonalNaive(season_length=7)),
    ]
    for name, model in model_specs:
        try:
            sf = StatsForecast(models=[model], freq="D", n_jobs=1)
            pred = sf.forecast(df=sf_data, h=horizon)
            pred = pred.reset_index()
            pred = pred.rename(columns={name: "forecast"})
            output[name] = pred[["unique_id", "ds", "forecast"]].clip(lower=0)
        except Exception as exc:
            print(f"{name} unavailable: {exc}")
            try:
                rows = []
                for uid, group in history.groupby("unique_id"):
                    values = group.sort_values("ds")["y"].astype(float).to_numpy()
                    if len(values) < 14:
                        continue
                    if name == "AutoETS":
                        from statsmodels.tsa.holtwinters import ExponentialSmoothing
                        fitted = ExponentialSmoothing(
                            values, trend="add", seasonal="add", seasonal_periods=7
                        ).fit(optimized=True)
                    else:
                        from statsmodels.tsa.arima.model import ARIMA
                        fitted = ARIMA(values, order=(1, 1, 1)).fit()
                    predictions = fitted.forecast(horizon)
                    dates = pd.date_range(history["ds"].max() + pd.Timedelta(days=1), periods=horizon, freq="D")
                    for ds, forecast in zip(dates, predictions):
                        rows.append({"unique_id": uid, "ds": ds, "forecast": max(0.0, float(forecast))})
                if rows:
                    output[name] = pd.DataFrame(rows)
                    continue
            except Exception as fallback_exc:
                print(f"{name} fallback unavailable: {fallback_exc}")
            continue
    return output


def rolling_origin_evaluate(history: pd.DataFrame, horizon: int = 14,
                            windows: int = 3,
                            selection_metric: str = "wape") -> tuple[pd.DataFrame, dict]:
    """Evaluate five models across expanding chronological forecast origins."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if windows < 1:
        raise ValueError("windows must be positive")
    if selection_metric not in {"mae", "rmse", "wape"}:
        raise ValueError("selection_metric must be mae, rmse, or wape")
    if len(history) < horizon * 2:
        return pd.DataFrame(), {}

    history = history.copy()
    history["ds"] = pd.to_datetime(history["ds"])
    history = history.sort_values(["unique_id", "ds"])
    distinct_dates = sorted(history["ds"].unique())
    if len(distinct_dates) < horizon * 2:
        return pd.DataFrame(), {}

    latest_origin = history["ds"].max() - pd.Timedelta(days=horizon)
    origins = pd.date_range(
        end=latest_origin,
        periods=max(1, windows),
        freq=f"{horizon}D",
    )
    origins = [origin for origin in origins if origin in distinct_dates]

    window_records = []
    predictions_by_model = {}
    for origin in origins:
        train = history[history["ds"] <= origin].copy()
        test_end = origin + pd.Timedelta(days=horizon)
        test = history[
            (history["ds"] > origin) & (history["ds"] <= test_end)
        ].copy()
        if train.empty or test.empty:
            continue

        candidates = {
            "Naive": naive_forecast(train, horizon),
            "SeasonalNaive": seasonal_naive_forecast(train, horizon),
            "RandomForest": random_forest_forecast(train, horizon),
        }
        candidates.update(statistical_forecasts(train, horizon))

        for name, pred in candidates.items():
            merged = test.merge(pred, on=["unique_id", "ds"], how="inner")
            if merged.empty:
                continue
            metrics = calculate_metrics(merged["y"], merged["forecast"])
            window_name = str(origin.date())
            window_records.append({
                "model": name,
                **metrics,
                "window": window_name,
                "forecast_origin": origin,
                "target_end": test_end,
            })
            predictions_by_model.setdefault(name, []).append(
                merged.assign(
                    forecast_origin=origin,
                    target_date=merged["ds"],
                )
            )

    if not window_records:
        return pd.DataFrame(), {}
    window_results = pd.DataFrame(window_records)
    aggregated = (
        window_results.groupby("model", as_index=False)[["mae", "rmse", "wape"]]
        .mean()
        .sort_values(selection_metric, na_position="last")
        .reset_index(drop=True)
    )
    aggregated.insert(0, "rank", range(1, len(aggregated) + 1))
    aggregated["windows"] = window_results.groupby("model")["window"].nunique().reindex(
        aggregated["model"]
    ).fillna(0).astype(int).values
    return aggregated, {
        "window_results": window_results,
        "predictions": predictions_by_model,
    }


def final_chronological_holdout(history: pd.DataFrame, horizon: int = 14) -> tuple[pd.DataFrame, dict]:
    """Preserve the original final chronological holdout as a separate evaluation."""
    return rolling_origin_evaluate(history, horizon=horizon, windows=1)
