"""Feature drift monitoring using PSI and KS tests."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

def calculate_psi(reference, current, bins=10):
    ref = np.asarray(reference, dtype=float); cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]; cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0: return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3: return 0.0
    edges[0] = -np.inf; edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))

def monitor_drift(reference, current, psi_threshold=0.20, p_threshold=0.01):
    ref = np.asarray(reference, dtype=float); cur = np.asarray(current, dtype=float)
    psi = calculate_psi(ref, cur)
    if len(ref) and len(cur):
        ks_stat, p_value = ks_2samp(ref, cur)
    else:
        ks_stat, p_value = 0.0, 1.0
    alert = psi >= psi_threshold or p_value < p_threshold
    return {
        "psi": round(psi, 5), "ks_statistic": round(float(ks_stat), 5),
        "ks_p_value": round(float(p_value), 8), "alert": bool(alert),
        "psi_threshold": psi_threshold, "p_value_threshold": p_threshold,
        "status": "DRIFT_DETECTED" if alert else "STABLE"
    }


def monitor_feature_drift(reference: pd.DataFrame, current: pd.DataFrame,
                          features: list[str], psi_warning: float = 0.10,
                          psi_critical: float = 0.25,
                          ks_threshold: float = 0.01) -> pd.DataFrame:
    rows = []
    for feature in features:
        if feature not in reference or feature not in current:
            continue
        result = monitor_drift(reference[feature], current[feature], psi_warning, ks_threshold)
        critical = result["psi"] >= psi_critical
        result.update({
            "feature": feature,
            "severity": "CRITICAL" if critical else ("WARNING" if result["alert"] else "OK"),
        })
        rows.append(result)
    return pd.DataFrame(rows)
