"""Train and evaluate the CRNN (CNN + BiLSTM + CTC) model for Word & Line recognition.

Supports:
1. IAM Handwriting Database (if words.txt + words/ exist in backend/dataset/iam/)
2. Genuine EMNIST Word-Sequence Corpus composed from NIST EMNIST character images

Run from the backend directory:
    python -m training.train_text
"""

from __future__ import annotations

import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import Config  # noqa: E402
from preprocessing.image_processing import prepare_crnn_word_image  # noqa: E402
from recognition.crnn import build_crnn_models  # noqa: E402
from recognition.ctc_decoder import compute_cer, compute_wer, ctc_greedy_decode  # noqa: E402
from training.emnist_loader import load_emnist_byclass  # noqa: E402

SAMPLE_VOCABULARY = [
    "HELLO", "WORLD", "COMPUTER", "STUDENT", "SCIENCE", "LEARNING", "PYTHON",
    "VISION", "NEURAL", "NETWORK", "RECOGNITION", "SYSTEM", "HANDWRITING",
    "DIGITAL", "PROJECT", "MODEL", "TRAIN", "SCORE", "DATA", "TEXT",
    "hello", "world", "computer", "student", "science", "learning", "python",
    "vision", "neural", "network", "system", "model", "text", "write",
    "Hello", "World", "Student", "Computer", "Python", "2026", "123", "4567",
]


def load_iam_words(iam_dir: Path, max_samples: int = 20000) -> Tuple[List[np.ndarray], List[str]]:
    """Parse IAM Handwriting words.txt + PNG word images if locally available."""
    words_txt = iam_dir / "words.txt"
    words_img_dir = iam_dir / "words"
    if not words_txt.exists() or not words_img_dir.exists():
        return [], []

    images: List[np.ndarray] = []
    labels: List[str] = []
    valid_chars = set(Config.CRNN_CHARSET)

    with open(words_txt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) < 9 or parts[1] != "ok":
                continue
            word_id = parts[0]
            transcription = " ".join(parts[8:])
            if not transcription or any(ch not in valid_chars for ch in transcription):
                continue

            sub_parts = word_id.split("-")
            if len(sub_parts) < 3:
                continue
            img_path = (
                words_img_dir
                / sub_parts[0]
                / f"{sub_parts[0]}-{sub_parts[1]}"
                / f"{word_id}.png"
            )
            if not img_path.exists():
                continue

            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            inv = 255 - img
            tensor = prepare_crnn_word_image(
                inv, Config.CRNN_IMG_HEIGHT, Config.CRNN_IMG_WIDTH
            )[0, :, :, 0]
            images.append(tensor)
            labels.append(transcription)
            if len(images) >= max_samples:
                break

    return images, labels


def build_emnist_word_corpus(
    num_train: int = 12000, num_test: int = 2000
) -> Tuple[np.ndarray, List[str], np.ndarray, List[str]]:
    """Compose multi-character word images from genuine NIST EMNIST character splits."""
    x_tr, y_tr, x_te, y_te, mapping = load_emnist_byclass(letters_only=False)
    char_to_idx = {v: k for k, v in mapping.items()}
    rng = np.random.default_rng(Config.RANDOM_SEED)

    def _index_by_class(x_arr: np.ndarray, y_arr: np.ndarray) -> dict[int, np.ndarray]:
        return {cls: x_arr[y_arr == cls] for cls in range(len(mapping))}

    tr_pools = _index_by_class(x_tr, y_tr)
    te_pools = _index_by_class(x_te, y_te)

    def _render_word(word: str, pools: dict[int, np.ndarray]) -> np.ndarray:
        glyphs = []
        for ch in word:
            cls = char_to_idx[ch]
            pool = pools[cls]
            sample = pool[int(rng.integers(0, len(pool)))]
            coords = np.argwhere(sample > 20)
            if coords.size > 0:
                y0, x0 = coords.min(axis=0)
                y1, x1 = coords.max(axis=0)
                crop = sample[y0 : y1 + 1, x0 : x1 + 1]
            else:
                crop = sample
            glyphs.append(crop)
            gap = int(rng.integers(1, 5))
            glyphs.append(np.zeros((crop.shape[0], gap), dtype=np.uint8))

        max_h = max(g.shape[0] for g in glyphs)
        aligned = []
        for g in glyphs:
            pad_top = max(0, (max_h - g.shape[0]) // 2)
            pad_bot = max(0, max_h - g.shape[0] - pad_top)
            aligned.append(
                np.pad(g, ((pad_top, pad_bot), (0, 0)), mode="constant", constant_values=0)
            )
        combined = np.concatenate(aligned, axis=1)
        return prepare_crnn_word_image(
            combined, Config.CRNN_IMG_HEIGHT, Config.CRNN_IMG_WIDTH
        )[0]

    def _make_split(count: int, pools: dict[int, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
        imgs = []
        words = []
        for _ in range(count):
            word = SAMPLE_VOCABULARY[int(rng.integers(0, len(SAMPLE_VOCABULARY)))]
            imgs.append(_render_word(word, pools))
            words.append(word)
        return np.array(imgs, dtype=np.float32), words

    x_train_words, y_train_words = _make_split(num_train, tr_pools)
    x_test_words, y_test_words = _make_split(num_test, te_pools)
    return x_train_words, y_train_words, x_test_words, y_test_words


def _encode_labels(words: List[str], charset: str, max_len: int) -> Tuple[np.ndarray, np.ndarray]:
    char_to_id = {ch: idx for idx, ch in enumerate(charset)}
    encoded = np.zeros((len(words), max_len), dtype=np.int32)
    lengths = np.zeros((len(words), 1), dtype=np.int32)
    for i, w in enumerate(words):
        ids = [char_to_id[c] for c in w if c in char_to_id][:max_len]
        encoded[i, : len(ids)] = ids
        lengths[i, 0] = len(ids)
    return encoded, lengths


def train_text_crnn() -> dict:
    """Train and evaluate the CRNN + CTC model and report genuine CER and WER."""
    os.environ["PYTHONHASHSEED"] = str(Config.RANDOM_SEED)
    random.seed(Config.RANDOM_SEED)
    np.random.seed(Config.RANDOM_SEED)
    import tensorflow as tf

    tf.random.set_seed(Config.RANDOM_SEED)
    Config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    iam_images, iam_labels = load_iam_words(Config.IAM_DIR)
    if len(iam_images) >= 500:
        dataset_source = "IAM Handwriting Words"
        split = int(0.85 * len(iam_images))
        x_train = np.expand_dims(np.array(iam_images[:split], dtype=np.float32), axis=-1)
        y_train_words = iam_labels[:split]
        x_test = np.expand_dims(np.array(iam_images[split:], dtype=np.float32), axis=-1)
        y_test_words = iam_labels[split:]
    else:
        dataset_source = "EMNIST Composed Handwriting Word Corpus"
        x_train, y_train_words, x_test, y_test_words = build_emnist_word_corpus()

    charset = Config.CRNN_CHARSET
    max_label_len = max(max(len(w) for w in y_train_words), max(len(w) for w in y_test_words))
    timesteps = Config.CRNN_IMG_WIDTH // 4

    y_train_enc, train_lbl_len = _encode_labels(y_train_words, charset, max_label_len)
    train_in_len = np.full((len(x_train), 1), timesteps, dtype=np.int32)
    dummy_target = np.zeros((len(x_train), 1), dtype=np.float32)

    inference_model, training_model = build_crnn_models(
        img_height=Config.CRNN_IMG_HEIGHT,
        img_width=Config.CRNN_IMG_WIDTH,
        num_chars=len(charset),
        learning_rate=0.001,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1
        ),
    ]

    history = training_model.fit(
        x=[x_train, y_train_enc, train_in_len, train_lbl_len],
        y=dummy_target,
        batch_size=64,
        epochs=20,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    inference_model.save(Config.TEXT_MODEL_PATH)

    # Evaluate genuine CER and WER on held-out test set
    raw_preds = inference_model.predict(x_test, batch_size=64, verbose=0)
    decoded_preds = [ctc_greedy_decode(raw_preds[i], charset)[0] for i in range(len(raw_preds))]
    cer = compute_cer(decoded_preds, y_test_words)
    wer = compute_wer(decoded_preds, y_test_words)

    metrics_payload = {
        "model_type": "crnn_ctc",
        "dataset": dataset_source,
        "test_samples": int(len(y_test_words)),
        "cer": round(cer, 4),
        "wer": round(wer, 4),
        "exact_word_accuracy": round(
            sum(p == g for p, g in zip(decoded_preds, y_test_words)) / max(1, len(y_test_words)),
            4,
        ),
        "training_history": {
            k: [float(v) for v in vals] for k, vals in history.history.items()
        },
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(Config.TEXT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    info_payload = {
        "model_name": inference_model.name,
        "model_type": "crnn_ctc",
        "framework": "TensorFlow / Keras (CNN + BiLSTM + CTC)",
        "dataset": dataset_source,
        "input_shape": [Config.CRNN_IMG_HEIGHT, Config.CRNN_IMG_WIDTH, 1],
        "charset": charset,
        "total_params": int(inference_model.count_params()),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(Config.TEXT_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(info_payload, f, indent=2)

    print(f"CRNN Text Training complete. CER: {cer:.4f} | WER: {wer:.4f}")
    return metrics_payload


if __name__ == "__main__":
    train_text_crnn()
