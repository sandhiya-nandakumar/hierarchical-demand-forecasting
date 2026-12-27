"""Local analytical persistence using Parquet and DuckDB."""
from pathlib import Path
import duckdb
import pandas as pd


def write_parquet(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def query_sales(database: str | Path, sql: str) -> pd.DataFrame:
    con = duckdb.connect(str(database))
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def connect(database: str | Path) -> duckdb.DuckDBPyConnection:
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(database))


def query_database(database: str | Path, sql: str,
                   parameters: list | tuple | None = None) -> pd.DataFrame:
    """Execute a reusable parameterized query against the local warehouse."""
    con = connect(database)
    try:
        if parameters is None:
            return con.execute(sql).df()
        return con.execute(sql, list(parameters)).df()
    finally:
        con.close()


def rebuild_warehouse(database: str | Path, datasets: dict[str, str | Path]) -> None:
    """Create or replace analytical views for named Parquet datasets."""
    con = connect(database)
    try:
        for name, path in datasets.items():
            safe_name = "".join(
                character if character.isalnum() or character == "_" else "_"
                for character in name
            )
            register_parquet(con, safe_name, path)
        available = set(datasets)
        if "hierarchy_forecasts" in available:
            con.execute(
                "CREATE OR REPLACE VIEW v_company_forecasts AS "
                "SELECT * FROM hierarchy_forecasts WHERE level = 'COMPANY'"
            )
        if "inventory_recommendations" in available:
            con.execute(
                "CREATE OR REPLACE VIEW v_inventory_risk AS "
                "SELECT * FROM inventory_recommendations "
                "WHERE recommended_replenishment > 0 "
                "ORDER BY recommended_replenishment DESC"
            )
        if "feature_drift" in available:
            con.execute(
                "CREATE OR REPLACE VIEW v_drift_alerts AS "
                "SELECT * FROM feature_drift WHERE severity <> 'OK'"
            )
        if "forecast_performance_alerts" in available:
            con.execute(
                "CREATE OR REPLACE VIEW v_performance_alert_history AS "
                "SELECT * FROM forecast_performance_alerts "
                "ORDER BY alert_date"
            )
    finally:
        con.close()


def register_parquet(con: duckdb.DuckDBPyConnection, name: str, path: str | Path) -> None:
    escaped = str(path).replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{escaped}')")
