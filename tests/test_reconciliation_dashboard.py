import pandas as pd

from src.hierarchy.reconcile import reconcile_bottom_up, validate_reconciliation


def test_reconciliation_failure_is_detectable():
    bottom = pd.DataFrame([
        {"unique_id": "S1__A", "ds": pd.Timestamp("2025-01-01"), "forecast": 10},
        {"unique_id": "S2__A", "ds": pd.Timestamp("2025-01-01"), "forecast": 20},
    ])
    mapping = pd.DataFrame([
        {"unique_id": "S1__A", "region": "R1", "store": "S1", "sku": "A"},
        {"unique_id": "S2__A", "region": "R2", "store": "S2", "sku": "A"},
    ])
    hierarchy = reconcile_bottom_up(bottom, mapping)
    hierarchy.loc[
        (hierarchy["level"] == "REGION") & (hierarchy["node"] == "R1"),
        "forecast",
    ] += 1
    validation = validate_reconciliation(hierarchy)
    assert not bool(validation.drop(columns="ds").all().all())
