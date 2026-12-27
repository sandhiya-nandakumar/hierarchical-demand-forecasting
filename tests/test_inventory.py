import pandas as pd
import pytest
from src.inventory.calculate import calculate_inventory


def test_inventory_calculation():
    hierarchy = pd.DataFrame([
        {"ds": pd.Timestamp("2025-01-01"), "region": "R", "store": "S", "sku": "A",
         "level": "SKU_STORE", "forecast": 10},
        {"ds": pd.Timestamp("2025-01-02"), "region": "R", "store": "S", "sku": "A",
         "level": "SKU_STORE", "forecast": 20},
    ])
    result = calculate_inventory(hierarchy, lead_time_days=7, service_level=0.95, on_hand=10)
    assert result.iloc[0]["average_daily_demand"] == 15
    assert result.iloc[0]["lead_time_demand"] == 105
    assert result.iloc[0]["recommended_replenishment"] >= 0
    assert "expected_shortage" in result.columns
    assert result.iloc[0]["expected_shortage"] >= 0


def test_inventory_accepts_series_specific_on_hand():
    hierarchy = pd.DataFrame([
        {"ds": pd.Timestamp("2025-01-01"), "region": "R", "store": "S",
         "sku": "A", "level": "SKU_STORE", "forecast": 10},
        {"ds": pd.Timestamp("2025-01-02"), "region": "R", "store": "S",
         "sku": "A", "level": "SKU_STORE", "forecast": 20},
    ])
    result = calculate_inventory(
        hierarchy,
        lead_time_days=7,
        service_level=0.95,
        on_hand={("R", "S", "A"): 20.0},
    )
    assert result.iloc[0]["on_hand"] == 20.0
    assert result.iloc[0]["recommended_replenishment"] >= 0


def test_inventory_rejects_invalid_service_level():
    with pytest.raises(ValueError):
        calculate_inventory(pd.DataFrame(columns=["region", "store", "sku", "ds", "forecast"]),
                           service_level=1.5)
