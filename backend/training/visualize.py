"""Generate genuine training and evaluation plots using Matplotlib.

Run from the backend directory:
    python -m training.visualize
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config  # noqa: E402


def generate_visualizations() -> list[Path]:
    """Create training accuracy, training loss, and confusion matrix plots."""
    if not Config.METRICS_PATH.exists():
        raise FileNotFoundError(
            "Evaluation metrics not found. Run 'python -m training.evaluate' first."
        )

    with open(Config.METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    history = metrics.get("training_history", {})
    epochs = history.get("epochs", [])
    Config.DOCS_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    # 1. Training vs Validation Accuracy
    if epochs and history.get("accuracy") and history.get("val_accuracy"):
        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        ax.plot(
            epochs,
            [v * 100 for v in history["accuracy"]],
            marker="o",
            linewidth=2,
            color="#2563eb",
            label="Training Accuracy",
        )
        ax.plot(
            epochs,
            [v * 100 for v in history["val_accuracy"]],
            marker="s",
            linewidth=2,
            color="#10b981",
            label="Validation Accuracy",
        )
        ax.set_title("CNN Training vs. Validation Accuracy (MNIST)", fontsize=13, pad=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")
        fig.tight_layout()
        acc_path = Config.DOCS_SCREENSHOTS_DIR / "training_accuracy.png"
        fig.savefig(acc_path)
        plt.close(fig)
        saved_paths.append(acc_path)

    # 2. Training vs Validation Loss
    if epochs and history.get("loss") and history.get("val_loss"):
        fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
        ax.plot(
            epochs,
            history["loss"],
            marker="o",
            linewidth=2,
            color="#ef4444",
            label="Training Loss",
        )
        ax.plot(
            epochs,
            history["val_loss"],
            marker="s",
            linewidth=2,
            color="#f59e0b",
            label="Validation Loss",
        )
        ax.set_title("CNN Training vs. Validation Loss (MNIST)", fontsize=13, pad=12)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Sparse Categorical Crossentropy")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right")
        fig.tight_layout()
        loss_path = Config.DOCS_SCREENSHOTS_DIR / "training_loss.png"
        fig.savefig(loss_path)
        plt.close(fig)
        saved_paths.append(loss_path)

    # 3. Confusion Matrix Heatmap
    cm = np.array(metrics.get("confusion_matrix", []))
    if cm.size > 0:
        fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(
            f"MNIST Test Confusion Matrix (Accuracy: {metrics['test_accuracy'] * 100:.2f}%)",
            fontsize=13,
            pad=12,
        )
        ticks = np.arange(10)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("Predicted Digit")
        ax.set_ylabel("True Digit")

        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    format(cm[i, j], "d"),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "#1e293b",
                    fontsize=9,
                )

        fig.tight_layout()
        cm_path = Config.DOCS_SCREENSHOTS_DIR / "confusion_matrix.png"
        fig.savefig(cm_path)
        plt.close(fig)
        saved_paths.append(cm_path)

    for p in saved_paths:
        print(f"Generated plot: {p.name}")
    return saved_paths


if __name__ == "__main__":
    generate_visualizations()
