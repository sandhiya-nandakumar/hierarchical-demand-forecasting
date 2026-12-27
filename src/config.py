"""Central project configuration."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURE_DIR = DATA_DIR / "features"
FORECAST_DIR = DATA_DIR / "forecasts"
MONITORING_DIR = DATA_DIR / "monitoring"
MODEL_DIR = DATA_DIR / "models"
DUCKDB_DIR = DATA_DIR / "warehouse"
DUCKDB_PATH = DUCKDB_DIR / "demand_forecasting.duckdb"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
REPORT_DIR = PROJECT_ROOT / "reports"

DEFAULT_HORIZON = 14
SEASON_LENGTH = 7
PSI_WARNING = 0.10
PSI_CRITICAL = 0.25
KS_P_VALUE_THRESHOLD = 0.01

