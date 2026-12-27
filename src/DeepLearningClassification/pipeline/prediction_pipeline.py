"""Load the evaluated ANN and its fitted preprocessor for single-customer inference."""

import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from ..entity.customer import FEATURES, parse_customer, prediction_result


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ModelUnavailable(RuntimeError):
    pass


class PredictionPipeline:
    def __init__(self, directory):
        from tensorflow import keras
        from ..utils.utils import load_object

        self.report = json.loads((directory / "evaluation.json").read_text())
        self.preprocessor = load_object(directory / "preprocessor.pkl")
        self.model = keras.models.load_model(directory / "model.keras", compile=False)

    def predict(self, values):
        import pandas as pd

        customer = parse_customer(values)
        frame = pd.DataFrame([customer], columns=FEATURES)
        inputs = self.preprocessor.transform(frame).astype("float32")
        score = float(self.model(inputs, training=False).numpy().item())
        return prediction_result(score, self.report)


@lru_cache(maxsize=1)
def _load_version(directory):
    try:
        return PredictionPipeline(directory)
    except Exception as exc:
        raise ModelUnavailable("The model bundle could not be loaded. Run python main.py to rebuild it.") from exc


@lru_cache(maxsize=1)
def _load_export(path):
    from .lite_pipeline import LitePredictionPipeline

    try:
        return LitePredictionPipeline(path)
    except Exception as exc:
        raise ModelUnavailable("The exported serving model could not be loaded.") from exc


def load_current_pipeline():
    if bundle := os.environ.get("CHURN_MODEL_BUNDLE"):
        return _load_export(bundle)

    from ..utils.utils import read_yaml_file

    config = read_yaml_file(PROJECT_ROOT / "config/config.yaml")
    root = PROJECT_ROOT / config["model_pipeline"]["root_dir"]
    try:
        version = (root / "current").read_text().strip()
        return _load_version(root / version)
    except FileNotFoundError as exc:
        raise ModelUnavailable("Run python main.py to create a complete model bundle.") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict churn for one customer supplied as JSON.")
    parser.add_argument("input", nargs="?", type=argparse.FileType("r"), default=sys.stdin,
                        help="JSON file, or read standard input")
    args = parser.parse_args()
    try:
        result = load_current_pipeline().predict(json.load(args.input))
    except (ValueError, ModelUnavailable) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2))
