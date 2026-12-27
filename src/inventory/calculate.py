"""Safety stock and replenishment calculations."""
import numpy as np
import pandas as pd
from scipy.stats import norm


def calculate_inventory(forecasts: pd.DataFrame, lead_time_days: int = 7,
                        service_level: float = 0.95,
                        on_hand: float | dict | pd.Series = 0.0) -> pd.DataFrame:
    if lead_time_days < 0:
        raise ValueError("lead_time_days cannot be negative")
    if not 0 < service_level < 1:
        raise ValueError("service_level must be between zero and one")
    if "forecast" not in forecasts:
        raise ValueError("forecasts require a 'forecast' column")
    z = float(norm.ppf(service_level))
    required = {"region", "store", "sku", "ds", "forecast"}
    if not required.issubset(forecasts.columns):
        raise ValueError("missing inventory hierarchy columns")

    bottom = forecasts[forecasts["level"] == "SKU_STORE"] if "level" in forecasts else forecasts
    out = bottom.groupby(["region", "store", "sku"], as_index=False)["forecast"].agg(
        average_daily_demand="mean",
        demand_variability=lambda s: float(np.std(s, ddof=1)) if len(s) > 1 else 0.0,
        total_forecast="sum",
    )
    out["lead_time_demand"] = out["average_daily_demand"] * lead_time_days
    out["safety_stock"] = z * out["demand_variability"] * np.sqrt(lead_time_days)
    out["reorder_point"] = out["lead_time_demand"] + out["safety_stock"]
    if isinstance(on_hand, dict):
        out["on_hand"] = [
            float(on_hand.get((region, store, sku),
                              on_hand.get(store, on_hand.get(sku, 0.0))))
            for region, store, sku in zip(out["region"], out["store"], out["sku"])
        ]
    elif isinstance(on_hand, pd.Series):
        out["on_hand"] = [
            float(on_hand.get((region, store, sku),
                              on_hand.get(store, on_hand.get(sku, 0.0))))
            for region, store, sku in zip(out["region"], out["store"], out["sku"])
        ]
    else:
        out["on_hand"] = float(on_hand)
    out["recommended_replenishment"] = np.maximum(
        0.0, out["reorder_point"] - out["on_hand"]
    )
    out["stockout_risk"] = 1.0 - service_level
    out["expected_shortage"] = (
        out["demand_variability"]
        * np.sqrt(lead_time_days)
        * (norm.pdf(z) - z * (1.0 - norm.cdf(z)))
        if lead_time_days > 0
        else 0.0
    )
    out["inventory_coverage_days"] = np.where(
        out["average_daily_demand"] > 0,
        out["on_hand"] / out["average_daily_demand"],
        np.inf,
    )
    return out
