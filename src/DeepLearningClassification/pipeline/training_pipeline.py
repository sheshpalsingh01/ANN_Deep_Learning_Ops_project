import json
import os
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..components.data_transformation import read_validated_data, transform_data
from ..components.model_training import train_model
from ..components.model_validation import evaluate_model
from ..config.configuration import ConfigurationManager
from ..logging.logger import logger
from .dataingestion_pipeline import DataIngestionPipeline


def tracked_run(settings):
    import mlflow
    from dotenv import dotenv_values

    uri = os.environ.get("MLFLOW_TRACKING_URI", settings["tracking_uri"])
    if uri == settings["tracking_uri"]:
        token = os.environ.get("MLFLOW_TRACKING_PASSWORD") or dotenv_values(".env").get("secret_access_key")
        if not token:
            raise ValueError("Set a DagsHub token in .env or set MLFLOW_TRACKING_PASSWORD.")
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", "sheshpalsingh2024")
        os.environ["MLFLOW_TRACKING_PASSWORD"] = token
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(settings["experiment"])
    return mlflow.start_run(run_name="churn-ann-pipeline")


def run_training(track=False):
    cfg = ConfigurationManager()
    settings = cfg.config["model_pipeline"]
    split = cfg.params["split"]
    training = cfg.params["training"]
    threshold = float(cfg.params["prediction"]["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("Set the prediction threshold between zero and one.")

    DataIngestionPipeline().initiate_data_ingestion()
    data = read_validated_data(cfg.config["data_validation"], cfg.schema)
    version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    root = Path(settings["root_dir"])
    run_dir = root / version
    run_dir.mkdir(parents=True)
    logger.info("Transforming %d customers for model %s", len(data), version)
    arrays = transform_data(data, cfg.schema["TARGET_COLUMN"], split, run_dir)
    sizes = {name: len(arrays[f"y_{name}"]) for name in ("train", "validation", "test")}

    with (tracked_run(settings) if track else nullcontext()) as run:
        history = train_model(arrays, training, split["seed"], run_dir)
        metrics = evaluate_model(run_dir, arrays, threshold)
        report = {
            "version": version, "threshold": threshold, "split_rows": sizes,
            "epochs": len(history["loss"]), "test_metrics": metrics,
        }
        if run:
            import mlflow

            mlflow.log_params({**split, **training, "threshold": threshold, "model_version": version})
            mlflow.log_params({f"{name}_rows": value for name, value in sizes.items()})
            for step in range(report["epochs"]):
                mlflow.log_metrics({k: v[step] for k, v in history.items()}, step=step + 1)
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items() if k != "confusion_matrix"})
            report["mlflow_run_id"] = run.info.run_id
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        (run_dir / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    # A reader sees either the previous complete bundle or this complete bundle.
    pending = root / f".current-{version}"
    pending.write_text(version + "\n")
    pending.replace(root / "current")
    logger.info("Published model %s. Held-out ROC AUC %.4f", version, metrics["roc_auc"])
    return report
