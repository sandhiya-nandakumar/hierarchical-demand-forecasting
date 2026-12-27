"""Time-safe calendar and demand features."""
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_values(["store", "sku", "ds"])
    out["day_of_week"] = out["ds"].dt.dayofweek
    out["month"] = out["ds"].dt.month
    out["day_of_year"] = out["ds"].dt.dayofyear
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype(int)
    out["sin_week"] = __import__("numpy").sin(2 * __import__("numpy").pi * out["day_of_week"] / 7)
    out["cos_week"] = __import__("numpy").cos(2 * __import__("numpy").pi * out["day_of_week"] / 7)

    for lag in (1, 7, 14):
        out[f"lag_{lag}"] = out.groupby(["store", "sku"])["y"].shift(lag)
    for window in (7, 28):
        out[f"rolling_mean_{window}"] = (
            out.groupby(["store", "sku"], sort=False)["y"]
            .transform(lambda s: s.shift(1).rolling(window, min_periods=max(2, window // 2)).mean())
        )
    out = out.dropna(subset=["lag_1", "lag_7", "rolling_mean_7"])
    return out
