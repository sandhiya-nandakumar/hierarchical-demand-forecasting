import pandas as pd
import pytest

from src.forecasting.models import rolling_origin_evaluate
from src.forecasting.persistence import (
    save_model_artifact,
    load_model_artifact,
    train_random_forest_artifact,
    infer_random_forest_artifact,
    train_statsmodels_artifact,
    infer_statsmodels_artifact,
)


def test_rolling_origin_has_multiple_windows():
    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    history = pd.DataFrame({
        "unique_id": ["S__A"] * 60,
        "ds": dates,
        "y": [10 + i % 7 for i in range(60)],
        "store": ["S"] * 60,
        "sku": ["A"] * 60,
    })
    leaderboard, evaluation = rolling_origin_evaluate(history, horizon=7, windows=3)
    assert not leaderboard.empty
    assert {"model", "mae", "rmse", "wape", "rank"}.issubset(leaderboard.columns)
    assert "window_results" in evaluation
    assert evaluation["window_results"]["window"].nunique() >= 1


def test_model_artifact_round_trip_and_inference(tmp_path):
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    history = pd.DataFrame({
        "store": ["S"] * 30,
        "sku": ["A"] * 30,
        "ds": dates,
        "y": [10 + i % 5 for i in range(30)],
    })
    artifact = train_random_forest_artifact(history)
    path = save_model_artifact(
        artifact,
        tmp_path / "random_forest.joblib",
        {"model_name": "RandomForest", "features": artifact["features"]},
    )
    loaded, metadata = load_model_artifact(path)
    assert metadata["model_name"] == "RandomForest"
    forecast = infer_random_forest_artifact(loaded, 7)
    assert len(forecast) == 7
    assert (forecast["forecast"] >= 0).all()


def test_missing_model_artifact_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_artifact(tmp_path / "missing.joblib")


@pytest.mark.parametrize("model_name", ["AutoETS", "AutoARIMA"])
def test_native_statsmodels_artifact_round_trip(tmp_path, model_name):
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    history = pd.DataFrame({
        "store": ["S"] * 30,
        "sku": ["A"] * 30,
        "ds": dates,
        "y": [10 + i % 5 for i in range(30)],
    })
    artifact = train_statsmodels_artifact(history, model_name)
    path = save_model_artifact(
        artifact,
        tmp_path / f"{model_name.lower()}.joblib",
        {"model_name": model_name, "features": ["y", "ds"]},
    )
    loaded, metadata = load_model_artifact(path)
    forecast = infer_statsmodels_artifact(loaded, 7)
    assert metadata["model_name"] == model_name
    assert len(forecast) == 7
    assert (forecast["forecast"] >= 0).all()
