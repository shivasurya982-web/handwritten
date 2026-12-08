"""Train a Convolutional Neural Network (CNN) on EMNIST Letters (A-Z, a-z).

Run from the backend directory:
    python -m training.train_characters
"""

from __future__ import annotations

import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config  # noqa: E402
from preprocessing.image_processing import preprocess_mnist_array  # noqa: E402
from training.emnist_loader import load_emnist_byclass  # noqa: E402


def build_character_cnn(
    input_shape: tuple[int, int, int] = (28, 28, 1),
    num_classes: int = 52,
    learning_rate: float = 0.001,
):
    """Build and compile the EMNIST 52-class (A-Z, a-z) CNN architecture."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential(
        [
            layers.Input(shape=input_shape, name="input_char"),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.45),
            layers.Dense(num_classes, activation="softmax", name="char_softmax"),
        ],
        name="emnist_character_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_character_cnn() -> dict:
    """Train and evaluate the EMNIST A-Z / a-z CNN and save artifacts."""
    os.environ["PYTHONHASHSEED"] = str(Config.RANDOM_SEED)
    random.seed(Config.RANDOM_SEED)
    np.random.seed(Config.RANDOM_SEED)
    import tensorflow as tf

    tf.random.set_seed(Config.RANDOM_SEED)
    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading EMNIST ByClass (A-Z, a-z)...")
    x_train_raw, y_train, x_test_raw, y_test, mapping = load_emnist_byclass(
        letters_only=True
    )
    x_train = preprocess_mnist_array(x_train_raw)
    x_test = preprocess_mnist_array(x_test_raw)

    rng = np.random.default_rng(Config.RANDOM_SEED)
    perm = rng.permutation(len(x_train))
    x_train = x_train[perm]
    y_train = y_train[perm]

    num_classes = len(mapping)
    model = build_character_cnn(
        input_shape=(Config.IMG_HEIGHT, Config.IMG_WIDTH, 1),
        num_classes=num_classes,
        learning_rate=Config.LEARNING_RATE,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        batch_size=Config.BATCH_SIZE,
        epochs=15,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(Config.CHAR_MODEL_PATH)
    test_loss, test_accuracy = model.evaluate(x_test, y_test, batch_size=256, verbose=0)
    y_pred = np.argmax(model.predict(x_test, batch_size=256, verbose=0), axis=1)

    cm = confusion_matrix(y_test, y_pred, labels=list(range(num_classes)))
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(num_classes)),
        target_names=[mapping[i] for i in range(num_classes)],
        output_dict=True,
        zero_division=0,
    )

    metrics_payload = {
        "model_type": "keras_cnn",
        "dataset": "EMNIST ByClass (A-Z, a-z)",
        "num_classes": num_classes,
        "test_samples": int(len(y_test)),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "training_history": {
            k: [float(v) for v in vals] for k, vals in history.history.items()
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": [
            {
                "label": mapping[i],
                "precision": round(float(report[mapping[i]]["precision"]), 4),
                "recall": round(float(report[mapping[i]]["recall"]), 4),
                "f1_score": round(float(report[mapping[i]]["f1-score"]), 4),
                "support": int(report[mapping[i]]["support"]),
            }
            for i in range(num_classes)
        ],
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(Config.CHAR_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    info_payload = {
        "model_name": model.name,
        "model_type": "keras_cnn",
        "framework": "TensorFlow / Keras",
        "dataset": "EMNIST ByClass (52 classes: A-Z, a-z)",
        "input_shape": [28, 28, 1],
        "num_classes": num_classes,
        "label_mapping": {str(k): v for k, v in mapping.items()},
        "total_params": int(model.count_params()),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(Config.CHAR_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(info_payload, f, indent=2)

    print(
        f"EMNIST Character CNN complete. Test Accuracy: {test_accuracy * 100:.2f}% "
        f"| Test Loss: {test_loss:.4f}"
    )
    return metrics_payload


if __name__ == "__main__":
    train_character_cnn()
