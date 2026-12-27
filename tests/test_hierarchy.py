import pandas as pd
from src.hierarchy.reconcile import reconcile_bottom_up, validate_reconciliation


def test_bottom_up_reconciliation():
    bottom = pd.DataFrame([
        {"unique_id": "S1__A", "ds": pd.Timestamp("2025-01-01"), "forecast": 10},
        {"unique_id": "S1__B", "ds": pd.Timestamp("2025-01-01"), "forecast": 20},
        {"unique_id": "S2__A", "ds": pd.Timestamp("2025-01-01"), "forecast": 30},
    ])
    mapping = pd.DataFrame([
        {"unique_id": "S1__A", "region": "R1", "store": "S1", "sku": "A"},
        {"unique_id": "S1__B", "region": "R1", "store": "S1", "sku": "B"},
        {"unique_id": "S2__A", "region": "R2", "store": "S2", "sku": "A"},
    ])
    hierarchy = reconcile_bottom_up(bottom, mapping)
    company = hierarchy.loc[hierarchy.level == "COMPANY", "forecast"].iloc[0]
    region = hierarchy.loc[hierarchy.level == "REGION", "forecast"].sum()
    checks = validate_reconciliation(hierarchy)
    assert company == 60
    assert region == 60
    assert bool(checks.drop(columns="ds").all().all())
