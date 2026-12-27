import argparse
import json

from src.DeepLearningClassification.pipeline.training_pipeline import run_training


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest data, train the ANN, evaluate it and publish it locally.")
    parser.add_argument("--track", action="store_true", help="Log training and test metrics to MLflow.")
    args = parser.parse_args()
    print(json.dumps(run_training(track=args.track), indent=2))
