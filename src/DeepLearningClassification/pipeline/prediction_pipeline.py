"""Load the evaluated ANN and its fitted preprocessor for single-customer inference."""

import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

from ..entity.customer import FEATURES, parse_customer
from ..utils.utils import load_object, read_yaml_file


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ModelUnavailable(RuntimeError):
    pass


class PredictionPipeline:
    def __init__(self, directory):
        from tensorflow import keras

        self.report = json.loads((directory / "evaluation.json").read_text())
        self.preprocessor = load_object(directory / "preprocessor.pkl")
        self.model = keras.models.load_model(directory / "model.keras", compile=False)

    def predict(self, values):
        customer = parse_customer(values)
        frame = pd.DataFrame([customer], columns=FEATURES)
        inputs = self.preprocessor.transform(frame).astype("float32")
        score = float(self.model(inputs, training=False).numpy().item())
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise RuntimeError("The model returned an invalid probability.")
        threshold = self.report["threshold"]
        return {
            "churn_probability": score, "predicted_class": int(score >= threshold),
            "threshold": threshold, "model_version": self.report["version"],
        }


@lru_cache(maxsize=1)
def _load_version(directory):
    try:
        return PredictionPipeline(directory)
    except Exception as exc:
        raise ModelUnavailable("The model bundle could not be loaded. Run python main.py to rebuild it.") from exc


def load_current_pipeline():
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
