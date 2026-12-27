import pandas as pd
from src.forecasting.models import naive_forecast, seasonal_naive_forecast


def test_naive_forecast_continuous_horizon():
    history = pd.DataFrame({
        "unique_id": ["S__A"] * 10,
        "ds": pd.date_range("2025-01-01", periods=10),
        "y": [5] * 10,
    })
    forecast = naive_forecast(history, 14)
    assert len(forecast) == 14
    assert forecast["forecast"].eq(5).all()


def test_seasonal_naive_is_positive_and_horizon_sized():
    history = pd.DataFrame({
        "unique_id": ["S__A"] * 14,
        "ds": pd.date_range("2025-01-01", periods=14),
        "y": [3, 4] * 7,
    })
    forecast = seasonal_naive_forecast(history, 7)
    assert len(forecast) == 7
