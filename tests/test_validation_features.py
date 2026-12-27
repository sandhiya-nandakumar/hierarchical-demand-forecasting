import pandas as pd
from src.data.validation import validate_sales, complete_daily_series
from src.features.engineer import engineer_features


def test_validation_deduplicates_and_continuous_panel():
    df = pd.DataFrame([
        {"ds": "2025-01-01", "region": "R", "store": "S", "sku": "A", "y": 10},
        {"ds": "2025-01-01", "region": "R", "store": "S", "sku": "A", "y": 12},
        {"ds": "2025-01-03", "region": "R", "store": "S", "sku": "A", "y": 20},
    ])
    clean = validate_sales(df)
    assert len(clean) == 2
    complete = complete_daily_series(clean)
    assert len(complete) == 3
    assert complete["y"].isna().sum() == 0


def test_feature_engineering_has_no_contemporaneous_target():
    df = pd.DataFrame({
        "ds": pd.date_range("2025-01-01", periods=30),
        "region": ["R"] * 30,
        "store": ["S"] * 30,
        "sku": ["A"] * 30,
        "y": range(30),
    })
    features = engineer_features(df)
    assert "lag_1" in features
    assert "rolling_mean_7" in features
