from pathlib import Path
import pandas as pd
from src.storage.warehouse import write_parquet, read_parquet, register_parquet, query_sales
import duckdb


def test_parquet_round_trip(tmp_path):
    frame = pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=3), "y": [1, 2, 3]})
    path = write_parquet(frame, tmp_path / "sales.parquet")
    assert read_parquet(path).equals(frame)


def test_duckdb_parquet_query(tmp_path):
    frame = pd.DataFrame({"store": ["S1", "S2"], "y": [10, 20]})
    path = write_parquet(frame, tmp_path / "sales.parquet")
    con = duckdb.connect()
    register_parquet(con, "sales", path)
    result = con.execute("SELECT SUM(y) AS total FROM sales").fetchdf()
    con.close()
    assert result.iloc[0]["total"] == 30
