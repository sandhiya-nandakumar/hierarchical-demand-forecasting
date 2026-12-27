import pandas as pd
from src.drift import calculate_psi, monitor_feature_drift
from src.monitoring.performance import rolling_forecast_performance


def test_psi_stable_and_shifted():
    reference = [1, 2, 3, 4, 5] * 20
    assert calculate_psi(reference, reference) < 0.01
    assert calculate_psi(reference, [20, 21, 22, 23, 24] * 20) > 0.2


def test_feature_drift_returns_separate_feature_rows():
    reference = pd.DataFrame({"y": [1, 2, 3] * 10, "price": [10, 11, 12] * 10})
    current = pd.DataFrame({"y": [1, 2, 3] * 10, "price": [20, 21, 22] * 10})
    report = monitor_feature_drift(reference, current, ["y", "price"])
    assert set(report["feature"]) == {"y", "price"}


def test_forecast_performance_is_separate_from_drift():
    report = rolling_forecast_performance(
        pd.Series([10, 12, 14, 16]), pd.Series([10, 10, 10, 10]), window=2
    )
    assert list(report.columns)[:3] == ["mae", "rmse", "wape"]
    assert "alert" not in report.columns or "degradation_alert" in report.columns
