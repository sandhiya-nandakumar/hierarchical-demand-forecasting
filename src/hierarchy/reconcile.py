"""Bottom-up reconciliation for the product-store-region-company hierarchy."""
import pandas as pd


def reconcile_bottom_up(bottom: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    if "forecast" not in bottom:
        raise ValueError("bottom forecasts require a 'forecast' column")
    frame = bottom.merge(mapping, on="unique_id", how="left")
    required = {"region", "store", "sku", "ds", "forecast"}
    if not required.issubset(frame.columns):
        raise ValueError("bottom forecasts and mapping are missing hierarchy fields")

    bottom_rows = frame.assign(level="SKU_STORE", node=frame["store"] + "/" + frame["sku"])
    store = frame.groupby(["ds", "region", "store"], as_index=False)["forecast"].sum()
    store = store.assign(level="STORE", node=store["store"], sku="ALL")
    region = frame.groupby(["ds", "region"], as_index=False)["forecast"].sum()
    region = region.assign(level="REGION", node=region["region"], store="ALL", sku="ALL")
    company = frame.groupby(["ds"], as_index=False)["forecast"].sum()
    company = company.assign(level="COMPANY", node="COMPANY", region="ALL", store="ALL", sku="ALL")

    columns = ["ds", "region", "store", "sku", "level", "node", "forecast"]
    result = pd.concat([
        bottom_rows[columns],
        store[columns],
        region[columns],
        company[columns],
    ], ignore_index=True)
    return result.sort_values(["ds", "level", "node"]).reset_index(drop=True)


def validate_reconciliation(hierarchy: pd.DataFrame) -> pd.DataFrame:
    """Check that every parent equals the sum of its visible children."""
    checks = []
    for ds, daily in hierarchy.groupby("ds"):
        company = float(daily.loc[daily["level"] == "COMPANY", "forecast"].sum())
        region_sum = float(daily.loc[daily["level"] == "REGION", "forecast"].sum())
        store_sum = float(daily.loc[daily["level"] == "STORE", "forecast"].sum())
        bottom_sum = float(daily.loc[daily["level"] == "SKU_STORE", "forecast"].sum())
        checks.append({
            "ds": ds,
            "company_equals_regions": abs(company - region_sum) < 1e-6,
            "company_equals_stores": abs(company - store_sum) < 1e-6,
            "company_equals_bottom": abs(company - bottom_sum) < 1e-6,
        })
    result = pd.DataFrame(checks)
    return result
