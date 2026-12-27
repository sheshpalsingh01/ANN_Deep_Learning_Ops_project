import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app import app
from src.DeepLearningClassification.components.data_transformation import transform_data
from src.DeepLearningClassification.components.model_training import train_model
from src.DeepLearningClassification.components.model_validation import evaluate_model
from src.DeepLearningClassification.entity.customer import FIELDS, FEATURES
from src.DeepLearningClassification.pipeline.prediction_pipeline import ModelUnavailable, PredictionPipeline


class ChurnPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        folder = Path(temp.name)
        cls.example = {f.name: f.example for f in FIELDS}
        data = pd.DataFrame([
            {**cls.example, "Age": 20 + i, "Geography": ("Germany", "France", "Spain")[i % 3],
             "Gender": ("Female", "Male")[i % 2], "Exited": i % 2}
            for i in range(80)
        ])
        split = {"seed": 7, "test_fraction": 0.2, "validation_fraction": 0.2}
        arrays = transform_data(data, "Exited", split, folder)
        settings = {"epochs": 1, "patience": 1, "batch_size": 16, "hidden_units": [4], "learning_rate": 0.001}
        train_model(arrays, settings, 7, folder)
        metrics = evaluate_model(folder, arrays, 0.5)
        report = {"version": "fixture", "threshold": 0.5, "test_metrics": metrics,
                  "split_rows": {"train": 48, "validation": 16, "test": 16}}
        (folder / "evaluation.json").write_text(json.dumps(report))
        cls.pipeline = PredictionPipeline(folder)
        development, test = train_test_split(data, test_size=.2, stratify=data.Exited, random_state=7)
        cls.train, _ = train_test_split(development, test_size=.25, stratify=development.Exited, random_state=7)
        cls.customer = test.iloc[0][FEATURES].to_dict()
        cls.score = float(cls.pipeline.model(arrays["x_test"][:1], training=False).numpy().item())

    def setUp(self):
        self.client = app.test_client()

    def test_saved_preprocessing_matches_training_and_held_out_scores(self):
        scaler = self.pipeline.preprocessor.named_transformers_["numeric"]
        index = list(scaler.feature_names_in_).index("Age")
        self.assertAlmostEqual(scaler.mean_[index], self.train.Age.mean())
        self.assertAlmostEqual(self.pipeline.predict(self.customer)["churn_probability"], self.score)
        self.assertEqual(np.sum(self.pipeline.report["test_metrics"]["confusion_matrix"]), 16)

    def test_form_and_api_use_saved_model(self):
        with patch("app.load_current_pipeline", return_value=self.pipeline):
            response = self.client.post("/api/predict", json=self.customer)
            self.assertEqual(response.status_code, 200)
            self.assertAlmostEqual(response.json["churn_probability"], self.score)
            self.assertEqual(response.json["predicted_class"], int(self.score >= 0.5))
            self.assertEqual(response.json["model_version"], "fixture")
            self.assertEqual(self.client.get("/").status_code, 200)
            page = self.client.post("/", data=self.customer)
            self.assertEqual(page.status_code, 200)
            self.assertIn(f"{self.score * 100:.1f}<small>%", page.get_data(as_text=True))

    def test_invalid_inputs(self):
        with patch("app.load_current_pipeline", return_value=self.pipeline):
            for payload in ([], {}, {**self.example, "Age": "NaN"}, {**self.example, "Gender": "unknown"},
                            {**self.example, "NumOfProducts": 1.5}, {**self.example, "IsActiveMember": 2},
                            {**self.example, "Exited": 1}):
                with self.subTest(payload=payload):
                    self.assertEqual(self.client.post("/api/predict", json=payload).status_code, 400)
            self.assertEqual(self.client.post("/api/predict", data="invalid").status_code, 415)

    def test_model_unavailable(self):
        with patch("app.load_current_pipeline", side_effect=ModelUnavailable("Train the model.")):
            self.assertEqual(self.client.get("/").status_code, 503)
            self.assertEqual(self.client.post("/api/predict", json=self.example).status_code, 503)
