"""Evaluate the trained MNIST CNN model on the 10,000-image test split.

Run from the backend directory:
    python -m training.evaluate
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config  # noqa: E402
from utils.preprocessing import preprocess_mnist_array  # noqa: E402


def evaluate_model() -> dict:
    """Load the saved model, evaluate on MNIST test data, and save metrics."""
    import tensorflow as tf

    if not Config.MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run 'python -m training.train' first."
        )

    model = tf.keras.models.load_model(Config.MODEL_PATH)
    _, (x_test_raw, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = preprocess_mnist_array(x_test_raw)

    print("Evaluating model on 10,000 MNIST test images...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, batch_size=128, verbose=0)

    probabilities = model.predict(x_test, batch_size=128, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    cm = confusion_matrix(y_test, y_pred, labels=list(range(Config.NUM_CLASSES)))
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(Config.NUM_CLASSES)),
        target_names=[str(i) for i in range(Config.NUM_CLASSES)],
        output_dict=True,
        zero_division=0,
    )

    history_data = {}
    if Config.HISTORY_PATH.exists():
        with open(Config.HISTORY_PATH, "r", encoding="utf-8") as f:
            history_data = json.load(f)

    per_class_metrics = []
    for digit in range(Config.NUM_CLASSES):
        entry = report[str(digit)]
        per_class_metrics.append(
            {
                "digit": digit,
                "precision": round(float(entry["precision"]), 4),
                "recall": round(float(entry["recall"]), 4),
                "f1_score": round(float(entry["f1-score"]), 4),
                "support": int(entry["support"]),
            }
        )

    metrics_payload = {
        "test_samples": int(len(y_test)),
        "correct_predictions": int((y_pred == y_test).sum()),
        "incorrect_predictions": int((y_pred != y_test).sum()),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "train_accuracy": history_data.get("final_train_accuracy"),
        "val_accuracy": history_data.get("final_val_accuracy"),
        "train_loss": history_data.get("final_train_loss"),
        "val_loss": history_data.get("final_val_loss"),
        "training_history": history_data,
        "confusion_matrix": cm.tolist(),
        "classification_report": per_class_metrics,
        "macro_avg": {
            "precision": round(float(report["macro avg"]["precision"]), 4),
            "recall": round(float(report["macro avg"]["recall"]), 4),
            "f1_score": round(float(report["macro avg"]["f1-score"]), 4),
        },
        "weighted_avg": {
            "precision": round(float(report["weighted avg"]["precision"]), 4),
            "recall": round(float(report["weighted avg"]["recall"]), 4),
            "f1_score": round(float(report["weighted avg"]["f1-score"]), 4),
        },
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(Config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(
        f"Test Accuracy: {test_accuracy * 100:.2f}% | Test Loss: {test_loss:.4f} "
        f"({metrics_payload['correct_predictions']}/{metrics_payload['test_samples']} correct)"
    )
    return metrics_payload


if __name__ == "__main__":
    evaluate_model()
