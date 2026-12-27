import os

import pandas as pd

from src.storage.warehouse import rebuild_warehouse, query_database
from src.mlflow_tracking import log_run


def test_rebuild_and_parameterized_warehouse_query(tmp_path):
    parquet_path = tmp_path / "raw.parquet"
    frame = pd.DataFrame({"store": ["S1", "S2"], "y": [10, 20]})
    frame.to_parquet(parquet_path, index=False)
    database = tmp_path / "warehouse.duckdb"
    rebuild_warehouse(database, {"raw_demand": parquet_path})
    result = query_database(
        database,
        "SELECT SUM(y) AS total FROM raw_demand WHERE store = ?",
        ["S1"],
    )
    assert result.iloc[0]["total"] == 10


def test_mlflow_logging_best_effort(tmp_path, monkeypatch):
    os.environ["MLFLOW_TRACKING_URI"] = f"file:{tmp_path.as_posix()}/mlruns"
    leaderboard = pd.DataFrame([{
        "model": "Naive",
        "mae": 2.0,
        "rmse": 3.0,
        "wape": 0.2,
    }])
    run_id = log_run(
        leaderboard,
        horizon=14,
        training_start="2025-01-01",
        training_end="2025-12-31",
        dataset_rows=100,
    )
    assert isinstance(run_id, str)
