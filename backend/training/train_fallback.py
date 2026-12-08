"""Train a local scikit-learn MLP fallback classifier on the MNIST dataset.

Used when TensorFlow native DLLs are blocked by OS Application Control policies
while keeping the primary Keras CNN pipeline (training/train.py) intact.

Run from the backend directory:
    python -m training.train_fallback
"""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.neural_network import MLPClassifier

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config  # noqa: E402
from utils.preprocessing import preprocess_mnist_array  # noqa: E402

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def load_mnist_npz() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load MNIST from local npz archive, downloading if missing."""
    Config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if not Config.MNIST_NPZ_PATH.exists():
        print("Downloading MNIST dataset archive (mnist.npz)...")
        urllib.request.urlretrieve(MNIST_URL, Config.MNIST_NPZ_PATH)

    with np.load(Config.MNIST_NPZ_PATH) as data:
        return (
            data["x_train"],
            data["y_train"],
            data["x_test"],
            data["y_test"],
        )


def train_fallback_model() -> dict:
    """Train and evaluate an MNIST MLPClassifier fallback using scikit-learn."""
    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    x_train_raw, y_train, x_test_raw, y_test = load_mnist_npz()

    # Use the exact same pixel normalization [0, 1] and flatten 28x28 -> 784
    x_train = preprocess_mnist_array(x_train_raw).reshape(len(x_train_raw), -1)
    x_test = preprocess_mnist_array(x_test_raw).reshape(len(x_test_raw), -1)

    print("Training local scikit-learn MLP fallback on 60,000 MNIST images...")
    clf = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=0.001,
        max_iter=20,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=4,
        random_state=Config.RANDOM_SEED,
        verbose=True,
    )
    clf.fit(x_train, y_train)

    y_pred = clf.predict(x_test)
    y_probs = clf.predict_proba(x_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    test_loss = float(log_loss(y_test, y_probs))
    train_acc = float(accuracy_score(y_train, clf.predict(x_train)))

    cm = confusion_matrix(y_test, y_pred, labels=list(range(Config.NUM_CLASSES)))
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(Config.NUM_CLASSES)),
        target_names=[str(i) for i in range(Config.NUM_CLASSES)],
        output_dict=True,
        zero_division=0,
    )

    joblib.dump(clf, Config.FALLBACK_MODEL_PATH, compress=3)

    per_class = [
        {
            "digit": d,
            "precision": round(float(report[str(d)]["precision"]), 4),
            "recall": round(float(report[str(d)]["recall"]), 4),
            "f1_score": round(float(report[str(d)]["f1-score"]), 4),
            "support": int(report[str(d)]["support"]),
        }
        for d in range(Config.NUM_CLASSES)
    ]

    metrics_payload = {
        "model_type": "sklearn_mlp_fallback",
        "test_samples": int(len(y_test)),
        "correct_predictions": int((y_pred == y_test).sum()),
        "incorrect_predictions": int((y_pred != y_test).sum()),
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "train_accuracy": train_acc,
        "iterations_trained": int(clf.n_iter_),
        "confusion_matrix": cm.tolist(),
        "classification_report": per_class,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(Config.FALLBACK_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    info_payload = {
        "model_name": "mnist_mlp_fallback",
        "model_type": "sklearn_mlp_fallback",
        "framework": "Scikit-learn MLPClassifier (Local Fallback)",
        "dataset": "MNIST (60,000 train / 10,000 test)",
        "input_shape": [Config.IMG_HEIGHT, Config.IMG_WIDTH, 1],
        "hidden_layers": [256, 128],
        "activation": "relu",
        "solver": "adam",
        "iterations_trained": int(clf.n_iter_),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(Config.FALLBACK_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(info_payload, f, indent=2)

    print(
        f"Fallback training complete. Test Accuracy: {test_acc * 100:.2f}% "
        f"| Test Loss: {test_loss:.4f}"
    )
    return metrics_payload


if __name__ == "__main__":
    train_fallback_model()
