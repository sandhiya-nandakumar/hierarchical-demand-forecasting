"""Forecast evaluation metrics and leaderboard helpers."""
import numpy as np
import pandas as pd


def mae(actual, predicted) -> float:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if len(actual) == 0:
        return float("nan")
    return float(np.mean(np.abs(actual - predicted)))


def rmse(actual, predicted) -> float:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if len(actual) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def wape(actual, predicted) -> float:
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    denominator = float(np.abs(actual).sum())
    if denominator == 0:
        return 0.0
    return float(np.abs(actual - predicted).sum() / denominator)


def calculate_metrics(actual, predicted) -> dict:
    return {"mae": mae(actual, predicted), "rmse": rmse(actual, predicted), "wape": wape(actual, predicted)}


def build_leaderboard(records: list[dict], metric: str = "wape") -> pd.DataFrame:
    if metric not in {"mae", "rmse", "wape"}:
        raise ValueError("metric must be mae, rmse, or wape")
    return pd.DataFrame(records).sort_values(metric, na_position="last").reset_index(drop=True)
