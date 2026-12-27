"""Generate reproducible hierarchical daily retail demand."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def generate(days=210, seed=7):
    if days < 30:
        raise ValueError("days must be at least 30")
    rng = np.random.default_rng(seed)
    end = pd.Timestamp("2025-12-31")
    dates = pd.date_range(end=end, periods=days, freq="D")
    regions = {"North": ["NORTH-01", "NORTH-02"], "South": ["SOUTH-01", "SOUTH-02"]}
    rows = []
    for region, stores in regions.items():
        for store_idx, store in enumerate(stores):
            for sku_idx in range(1, 9):
                sku = f"SKU-{sku_idx:03d}"
                base = 18 + sku_idx * 2.7 + store_idx * 3
                trend = rng.uniform(-0.015, 0.04)
                phase = rng.uniform(0, 2*np.pi)
                for t, date in enumerate(dates):
                    weekly = 1 + 0.22 * np.sin(2*np.pi*t/7 + phase)
                    annualish = 1 + 0.08 * np.sin(2*np.pi*t/45)
                    promotion = 1.45 if rng.random() < 0.035 else 1.0
                    price = round(9.5 + (sku_idx % 5) * 3.25 + store_idx * 0.4, 2)
                    noise = rng.normal(1, 0.13)
                    demand = max(0, int(round(base * (1 + trend*t/100) * weekly * annualish * promotion * noise)))
                    inventory = max(0, int(demand * 1.8 + rng.integers(-5, 18)))
                    rows.append({
                        "ds": date, "region": region, "store": store, "sku": sku,
                        "price": price, "promotion": int(promotion > 1),
                        "inventory": inventory, "y": demand,
                    })
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=210)
    ap.add_argument("--output", default="data/raw/demand.csv")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    df = generate(args.days, args.seed)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Generated {len(df):,} daily SKU-store rows at {out}")
if __name__ == "__main__": main()
