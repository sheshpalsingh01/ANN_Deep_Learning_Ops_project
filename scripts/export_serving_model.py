"""Export the selected local Keras model and its fitted preprocessing for Docker."""

import json
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import tensorflow as tf

from src.DeepLearningClassification.entity.customer import FIELDS
from src.DeepLearningClassification.pipeline.prediction_pipeline import PROJECT_ROOT, PredictionPipeline
from src.DeepLearningClassification.utils.utils import read_yaml_file


def export():
    config = read_yaml_file(PROJECT_ROOT / "config/config.yaml")
    root = PROJECT_ROOT / config["model_pipeline"]["root_dir"]
    version = (root / "current").read_text().strip()
    pipeline = PredictionPipeline(root / version)
    if pipeline.report["version"] != version:
        raise ValueError("The evaluation report does not match the selected model.")
    fitted = pipeline.preprocessor
    scaler = fitted.named_transformers_["numeric"]
    encoder = fitted.named_transformers_["categorical"]
    if [t[0] for t in fitted.transformers_] != ["numeric", "categorical"] or encoder.drop is not None:
        raise ValueError("The exporter requires the project's numeric scaler followed by full one-hot encoding.")
    numeric = list(zip(scaler.feature_names_in_, scaler.mean_.tolist(), scaler.scale_.tolist(), strict=True))
    indicators = [(name, str(category)) for name, categories in
                  zip(encoder.feature_names_in_, encoder.categories_, strict=True) for category in categories]
    model = tf.lite.TFLiteConverter.from_keras_model(pipeline.model).convert()

    # Only synthetic profiles are included as reference values for the container smoke test.
    example = {field.name: field.example for field in FIELDS}
    checks = []
    for i, (geography, gender) in enumerate(product(("France", "Germany", "Spain"), ("Female", "Male"))):
        profile = {**example, "Geography": geography, "Gender": gender, "Age": 29 + 6*i,
                   "Balance": 23000*i, "IsActiveMember": i % 2, "HasCrCard": (i+1) % 2,
                   "NumOfProducts": 1 + i % 4}
        checks.append({"input": profile, "expected": pipeline.predict(profile)})
    metadata = {"report": pipeline.report, "numeric": numeric, "indicators": indicators}
    target = PROJECT_ROOT / "deploy/churn.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as output:
        pending = Path(output.name)
    try:
        with ZipFile(pending, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("model.tflite", model)
            archive.writestr("metadata.json", json.dumps(metadata))
            archive.writestr("checks.json", json.dumps(checks))
        pending.chmod(0o644)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Exported {version} to {target}")


if __name__ == "__main__":
    export()
