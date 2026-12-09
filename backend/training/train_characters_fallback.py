"""Train local scikit-learn EMNIST fallback models using HOG + Pixel features.

Trains:
1. character_fallback_mlp.pkl (52 classes: A-Z, a-z) for Mode 3 Alphabet Recognition
2. alphanum_fallback_mlp.pkl (62 classes: 0-9, A-Z, a-z) for segmented Word/Text fallback

Run from the backend directory:
    python -m training.train_characters_fallback
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.neural_network import MLPClassifier

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config  # noqa: E402
from preprocessing.image_processing import extract_hog_pixel_features  # noqa: E402
from training.emnist_loader import load_emnist_byclass  # noqa: E402


def _balanced_subsample(
    x: np.ndarray, y: np.ndarray, max_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cap samples per class so rare uppercase/lowercase letters remain well-represented."""
    rng = np.random.default_rng(seed)
    selected_idx = []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        if len(cls_idx) > max_per_class:
            cls_idx = rng.choice(cls_idx, size=max_per_class, replace=False)
        selected_idx.append(cls_idx)
    merged = np.concatenate(selected_idx)
    rng.shuffle(merged)
    return x[merged], y[merged]


def _train_single_mlp(
    x_train_raw: np.ndarray,
    y_train: np.ndarray,
    x_test_raw: np.ndarray,
    y_test: np.ndarray,
    mapping: Dict[int, str],
    model_path: Path,
    metrics_path: Path,
    info_path: Path | None,
    max_per_class: int,
    label: str,
) -> dict:
    x_sub, y_sub = _balanced_subsample(
        x_train_raw, y_train, max_per_class=max_per_class, seed=Config.RANDOM_SEED
    )
    print(f"Extracting HOG + Pixel features for {label}...", flush=True)
    x_train_feats = extract_hog_pixel_features(x_sub)
    x_test_feats = extract_hog_pixel_features(x_test_raw)

    num_classes = len(mapping)
    print(
        f"Training {label} ({num_classes} classes, {len(x_train_feats)} balanced train / "
        f"{len(x_test_feats)} test samples, {x_train_feats.shape[1]} features)...",
        flush=True,
    )

    clf = MLPClassifier(
        hidden_layer_sizes=(384, 192),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=25,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=4,
        random_state=Config.RANDOM_SEED,
        verbose=True,
    )
    clf.fit(x_train_feats, y_sub)

    y_pred = clf.predict(x_test_feats)
    y_probs = clf.predict_proba(x_test_feats)
    test_acc = float(accuracy_score(y_test, y_pred))
    test_loss = float(log_loss(y_test, y_probs, labels=list(range(num_classes))))

    cm = confusion_matrix(y_test, y_pred, labels=list(range(num_classes)))
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(num_classes)),
        target_names=[mapping[i] for i in range(num_classes)],
        output_dict=True,
        zero_division=0,
    )

    payload = {
        "model": clf,
        "mapping": mapping,
        "feature_mode": "hog_pixels",
        "model_type": "sklearn_mlp_fallback",
    }
    joblib.dump(payload, model_path, compress=3)

    metrics_payload = {
        "model_type": "sklearn_mlp_fallback",
        "feature_mode": "hog_pixels",
        "dataset": f"EMNIST ByClass ({num_classes} classes)",
        "num_classes": num_classes,
        "train_samples_used": int(len(x_train_feats)),
        "test_samples": int(len(y_test)),
        "correct_predictions": int((y_pred == y_test).sum()),
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "iterations_trained": int(clf.n_iter_),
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
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    if info_path is not None:
        info_payload = {
            "model_name": label,
            "model_type": "sklearn_mlp_fallback",
            "feature_mode": "hog_pixels",
            "framework": "Scikit-learn MLPClassifier + OpenCV HOG (Local EMNIST Fallback)",
            "dataset": f"EMNIST ByClass ({num_classes} classes)",
            "input_shape": [Config.IMG_HEIGHT, Config.IMG_WIDTH, 1],
            "num_classes": num_classes,
            "label_mapping": {str(k): v for k, v in mapping.items()},
            "hidden_layers": [384, 192],
            "iterations_trained": int(clf.n_iter_),
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info_payload, f, indent=2)

    print(
        f"{label} complete. Test Accuracy: {test_acc * 100:.2f}% | Test Loss: {test_loss:.4f}",
        flush=True,
    )
    return metrics_payload


def train_character_fallbacks(force: bool = False) -> None:
    """Train both 52-class alphabet fallback and 62-class alphanumeric fallback."""
    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if force or not Config.CHAR_FALLBACK_MODEL_PATH.exists():
        x_tr_l, y_tr_l, x_te_l, y_te_l, map_l = load_emnist_byclass(letters_only=True)
        _train_single_mlp(
            x_tr_l,
            y_tr_l,
            x_te_l,
            y_te_l,
            map_l,
            model_path=Config.CHAR_FALLBACK_MODEL_PATH,
            metrics_path=Config.CHAR_FALLBACK_METRICS_PATH,
            info_path=Config.CHAR_FALLBACK_INFO_PATH,
            max_per_class=2200,
            label="emnist_letters_fallback",
        )

    if force or not Config.ALPHANUM_FALLBACK_MODEL_PATH.exists():
        x_tr_all, y_tr_all, x_te_all, y_te_all, map_all = load_emnist_byclass(
            letters_only=False
        )
        _train_single_mlp(
            x_tr_all,
            y_tr_all,
            x_te_all,
            y_te_all,
            map_all,
            model_path=Config.ALPHANUM_FALLBACK_MODEL_PATH,
            metrics_path=Config.ALPHANUM_FALLBACK_METRICS_PATH,
            info_path=None,
            max_per_class=2000,
            label="emnist_alphanum_fallback",
        )


if __name__ == "__main__":
    train_character_fallbacks(force="--force" in sys.argv)
