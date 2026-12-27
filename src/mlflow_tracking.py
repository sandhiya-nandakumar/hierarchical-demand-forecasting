"""Best-effort local MLflow experiment tracking."""
import os
from pathlib import Path


def log_run(leaderboard, horizon: int, training_start, training_end, dataset_rows: int,
            model_dir: str | Path | None = None,
            rolling_results: str | Path | None = None) -> str:
    try:
        import mlflow
        uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("hierarchical-demand-forecasting")
        with mlflow.start_run(run_name="model-selection") as run:
            mlflow.log_param("horizon", horizon)
            mlflow.log_param("training_start", str(training_start))
            mlflow.log_param("training_end", str(training_end))
            mlflow.log_param("dataset_rows", dataset_rows)
            if len(leaderboard):
                mlflow.log_params({"selected_model": leaderboard.iloc[0]["model"]})
                for _, row in leaderboard.iterrows():
                    mlflow.log_metrics({
                        f"{row['model']}_mae": row["mae"],
                        f"{row['model']}_rmse": row["rmse"],
                        f"{row['model']}_wape": row["wape"],
                    })
            if model_dir:
                model_dir = Path(model_dir)
                for artifact in model_dir.glob("*"):
                    if artifact.is_file():
                        mlflow.log_artifact(str(artifact), "model")
            if rolling_results:
                rolling_results = Path(rolling_results)
                if rolling_results.exists():
                    mlflow.log_artifact(str(rolling_results), "evaluation")
            return run.info.run_id
    except Exception as exc:
        print(f"MLflow tracking unavailable; core pipeline continuing: {exc}")
        return ""
