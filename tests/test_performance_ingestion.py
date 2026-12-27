import pandas as pd

from src.monitoring.performance import (
    build_forecast_history,
    ingest_actuals,
    calculate_forecast_performance,
)


def test_future_forecasts_remain_unmatched():
    forecasts = pd.DataFrame({
        "unique_id": ["S1__A"],
        "ds": [pd.Timestamp("2026-01-10")],
        "forecast": [12.0],
    })
    history = build_forecast_history(forecasts, "Naive", pd.Timestamp("2026-01-01"))
    actuals = pd.DataFrame({
        "ds": [pd.Timestamp("2025-12-31")],
        "unique_id": ["S1__A"],
        "y": [10.0],
    })
    matched = ingest_actuals(history, actuals)
    assert matched["matched"].sum() == 0
    performance = calculate_forecast_performance(matched)
    assert performance.empty


def test_actual_matching_and_missing_actuals():
    forecast_history = pd.DataFrame({
        "forecast_origin": [pd.Timestamp("2025-12-31")] * 3,
        "target_date": [
            pd.Timestamp("2026-01-01"),
            pd.Timestamp("2026-01-02"),
            pd.Timestamp("2026-01-03"),
        ],
        "unique_id": ["S1__A"] * 3,
        "model": ["Naive"] * 3,
        "predicted_demand": [10.0, 10.0, 10.0],
        "actual_demand": [pd.NA, pd.NA, pd.NA],
        "matched": [False] * 3,
    })
    actuals = pd.DataFrame({
        "ds": [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-03")],
        "unique_id": ["S1__A", "S1__A"],
        "y": [12.0, 8.0],
    })
    matched = ingest_actuals(forecast_history, actuals)
    assert matched["matched"].sum() == 2
    performance = calculate_forecast_performance(matched)
    assert len(performance) == 2
    assert performance["observations"].iloc[-1] == 2
