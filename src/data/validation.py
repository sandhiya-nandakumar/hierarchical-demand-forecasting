"""Validation and cleaning for retail sales data."""
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"ds", "region", "store", "sku", "y"}


def validate_sales(df: pd.DataFrame, raise_on_error: bool = True) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    clean = df.copy()
    clean["ds"] = pd.to_datetime(clean["ds"], errors="coerce")
    clean["y"] = pd.to_numeric(clean["y"], errors="coerce")

    before = len(clean)
    clean = clean.drop_duplicates(["ds", "store", "sku"], keep="last")
    clean = clean.dropna(subset=["ds", "region", "store", "sku"])
    clean = clean[clean["y"].notna() & clean["y"].ge(0)]

    if raise_on_error and len(clean) == 0:
        raise ValueError("No valid sales rows remain after cleaning")
    clean.attrs["dropped_rows"] = before - len(clean)
    return clean.sort_values(["ds", "region", "store", "sku"]).reset_index(drop=True)


def complete_daily_series(df: pd.DataFrame) -> pd.DataFrame:
    """Create a continuous daily panel and interpolate missing numeric features."""
    out = df.copy()
    keys = ["region", "store", "sku"]
    frames = []
    for _, group in out.groupby(keys, sort=True):
        panel = group.set_index("ds").asfreq("D")
        panel[keys] = panel[keys].ffill().bfill()
        panel["y"] = panel["y"].interpolate(method="time", limit_direction="both").clip(lower=0)
        for column in ("price", "promotion", "inventory"):
            if column in panel:
                panel[column] = pd.to_numeric(panel[column], errors="coerce")
                panel[column] = panel[column].interpolate(method="time", limit_direction="both")
        panel = panel.reset_index()
        frames.append(panel)
    return pd.concat(frames, ignore_index=True).sort_values(["ds", "region", "store", "sku"])


def remove_sales_outliers(df: pd.DataFrame, iqr_multiplier: float = 3.0) -> pd.DataFrame:
    out = df.copy()
    if iqr_multiplier <= 0:
        raise ValueError("iqr_multiplier must be positive")
    for _, group_index in out.groupby(["store", "sku"]).groups.items():
        values = out.loc[group_index, "y"].to_numpy(dtype=float)
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        lower, upper = max(0.0, q1 - iqr_multiplier * iqr), q3 + iqr_multiplier * iqr
        out.loc[group_index, "y"] = np.clip(out.loc[group_index, "y"], lower, upper)
    return out
