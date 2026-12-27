import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from tensorflow import keras


def evaluate_model(run_dir, arrays, threshold):
    model = keras.models.load_model(run_dir / "model.keras", compile=False)
    y = arrays["y_test"]
    scores = model(arrays["x_test"], training=False).numpy().ravel().astype(float)
    if not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Model returned invalid probabilities on the test set.")
    labels = scores >= threshold
    return {
        "accuracy": float(accuracy_score(y, labels)),
        "precision": float(precision_score(y, labels, zero_division=0)),
        "recall": float(recall_score(y, labels, zero_division=0)),
        "f1": float(f1_score(y, labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "log_loss": float(log_loss(y, scores, labels=[0, 1])),
        "majority_accuracy": float(np.bincount(y).max() / len(y)),
        "confusion_matrix": confusion_matrix(y, labels, labels=[0, 1]).tolist(),
    }
