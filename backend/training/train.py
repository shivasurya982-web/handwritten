"""Train a Convolutional Neural Network (CNN) on the MNIST dataset.

Run from the backend directory:
    python -m training.train
"""

from __future__ import annotations

import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Ensure backend root is importable when invoked as a script or module
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config  # noqa: E402
from utils.preprocessing import preprocess_mnist_array  # noqa: E402


def set_reproducible_seeds(seed: int) -> None:
    """Set Python, NumPy, and TensorFlow random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf

    tf.random.set_seed(seed)


def build_cnn_model(
    input_shape: tuple[int, int, int] = (28, 28, 1),
    num_classes: int = 10,
    learning_rate: float = 0.001,
):
    """Build and compile the MNIST CNN architecture."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential(
        [
            layers.Input(shape=input_shape, name="input_image"),
            layers.Conv2D(
                32, (3, 3), activation="relu", padding="same", name="conv2d_1"
            ),
            layers.Conv2D(
                32, (3, 3), activation="relu", padding="same", name="conv2d_2"
            ),
            layers.MaxPooling2D(pool_size=(2, 2), name="max_pool_1"),
            layers.Dropout(0.25, name="dropout_1"),
            layers.Conv2D(
                64, (3, 3), activation="relu", padding="same", name="conv2d_3"
            ),
            layers.Conv2D(
                64, (3, 3), activation="relu", padding="same", name="conv2d_4"
            ),
            layers.MaxPooling2D(pool_size=(2, 2), name="max_pool_2"),
            layers.Dropout(0.25, name="dropout_2"),
            layers.Flatten(name="flatten"),
            layers.Dense(128, activation="relu", name="dense_1"),
            layers.Dropout(0.5, name="dropout_3"),
            layers.Dense(num_classes, activation="softmax", name="output_softmax"),
        ],
        name="mnist_digit_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_dataset_metadata(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, y_test: np.ndarray
) -> None:
    """Save MNIST dataset statistics (counts and class distributions) to dataset/."""
    Config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    train_counts = {str(d): int((y_train == d).sum()) for d in range(10)}
    test_counts = {str(d): int((y_test == d).sum()) for d in range(10)}

    metadata = {
        "dataset_name": "MNIST Handwritten Digits",
        "source": "tf.keras.datasets.mnist",
        "image_dimensions": [Config.IMG_HEIGHT, Config.IMG_WIDTH, 1],
        "num_classes": Config.NUM_CLASSES,
        "train_samples": int(len(x_train)),
        "test_samples": int(len(x_test)),
        "train_class_distribution": train_counts,
        "test_class_distribution": test_counts,
    }
    with open(Config.DATASET_DIR / "mnist_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def extract_model_info(model, epochs_trained: int) -> dict:
    """Extract architecture layer details and parameter counts for the API."""
    layers_summary = []
    for layer in model.layers:
        output_shape = getattr(layer, "output", None)
        shape_list = (
            [int(dim) if dim is not None else None for dim in output_shape.shape]
            if output_shape is not None
            else []
        )
        layers_summary.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": shape_list,
                "params": int(layer.count_params()),
            }
        )

    total_params = int(model.count_params())
    trainable_params = int(
        sum(np.prod(v.shape) for v in model.trainable_weights)
    )
    non_trainable_params = total_params - trainable_params

    return {
        "model_name": model.name,
        "framework": "TensorFlow / Keras",
        "dataset": "MNIST (60,000 train / 10,000 test)",
        "input_shape": [Config.IMG_HEIGHT, Config.IMG_WIDTH, 1],
        "num_classes": Config.NUM_CLASSES,
        "classes": [str(i) for i in range(Config.NUM_CLASSES)],
        "optimizer": "Adam",
        "learning_rate": Config.LEARNING_RATE,
        "loss_function": "sparse_categorical_crossentropy",
        "batch_size": Config.BATCH_SIZE,
        "epochs_configured": Config.EPOCHS,
        "epochs_trained": epochs_trained,
        "validation_split": Config.VALIDATION_SPLIT,
        "random_seed": Config.RANDOM_SEED,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "layers": layers_summary,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def train_model() -> dict:
    """Run the full MNIST CNN training pipeline and persist artifacts."""
    set_reproducible_seeds(Config.RANDOM_SEED)
    import tensorflow as tf

    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MNIST dataset...")
    (x_train_raw, y_train), (x_test_raw, y_test) = tf.keras.datasets.mnist.load_data()
    save_dataset_metadata(x_train_raw, y_train, x_test_raw, y_test)

    x_train = preprocess_mnist_array(x_train_raw)

    # Deterministic shuffle before validation_split
    rng = np.random.default_rng(Config.RANDOM_SEED)
    perm = rng.permutation(len(x_train))
    x_train = x_train[perm]
    y_train = y_train[perm]

    model = build_cnn_model(
        input_shape=(Config.IMG_HEIGHT, Config.IMG_WIDTH, 1),
        num_classes=Config.NUM_CLASSES,
        learning_rate=Config.LEARNING_RATE,
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    print(
        f"Starting CNN training (epochs={Config.EPOCHS}, batch_size={Config.BATCH_SIZE})..."
    )
    history = model.fit(
        x_train,
        y_train,
        batch_size=Config.BATCH_SIZE,
        epochs=Config.EPOCHS,
        validation_split=Config.VALIDATION_SPLIT,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(Config.MODEL_PATH)
    print(f"Saved trained model to {Config.MODEL_PATH.name}")

    history_dict = {
        key: [float(val) for val in values]
        for key, values in history.history.items()
    }
    epochs_trained = len(history_dict.get("accuracy", []))
    history_payload = {
        "epochs": list(range(1, epochs_trained + 1)),
        "accuracy": history_dict.get("accuracy", []),
        "val_accuracy": history_dict.get("val_accuracy", []),
        "loss": history_dict.get("loss", []),
        "val_loss": history_dict.get("val_loss", []),
        "final_train_accuracy": float(history_dict["accuracy"][-1]),
        "final_val_accuracy": float(history_dict["val_accuracy"][-1]),
        "final_train_loss": float(history_dict["loss"][-1]),
        "final_val_loss": float(history_dict["val_loss"][-1]),
    }

    with open(Config.HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    model_info = extract_model_info(model, epochs_trained)
    with open(Config.MODEL_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)

    print("Training complete.")
    return history_payload


if __name__ == "__main__":
    train_model()
