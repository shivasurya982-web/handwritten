"""Application configuration for the Handwritten Text & Digit Recognition backend."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Base configuration loaded from environment variables with safe defaults."""

    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "dev-local-only-key-change-in-prod")
    DEBUG = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    HOST = os.environ.get("FLASK_HOST", "0.0.0.0")
    PORT = int(os.environ.get("FLASK_PORT", "5000"))

    CORS_ORIGINS = [
        origin.strip()
        for origin in os.environ.get(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    ]

    # Allow up to 6 MB for high-resolution uploaded handwriting photos
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH", str(6 * 1024 * 1024)))

    # Directories (kept internal; never exposed in API responses)
    DATASET_DIR = BASE_DIR / "dataset"
    MNIST_NPZ_PATH = DATASET_DIR / "mnist.npz"
    EMNIST_DIR = DATASET_DIR / "emnist"
    IAM_DIR = DATASET_DIR / "iam"
    TEXT_CORPUS_DIR = DATASET_DIR / "text_words"

    MODELS_DIR = BASE_DIR / "models"
    # Mode 1 & 2: Digits (0-9)
    MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(MODELS_DIR / "digit_model.keras")))
    HISTORY_PATH = MODELS_DIR / "training_history.json"
    METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"
    MODEL_INFO_PATH = MODELS_DIR / "model_info.json"
    FALLBACK_MODEL_PATH = MODELS_DIR / "fallback_mlp.pkl"
    FALLBACK_METRICS_PATH = MODELS_DIR / "fallback_metrics.json"
    FALLBACK_INFO_PATH = MODELS_DIR / "fallback_info.json"

    # Mode 3: Characters (A-Z, a-z via EMNIST)
    CHAR_MODEL_PATH = MODELS_DIR / "character_model.keras"
    CHAR_METRICS_PATH = MODELS_DIR / "character_metrics.json"
    CHAR_INFO_PATH = MODELS_DIR / "character_info.json"
    CHAR_FALLBACK_MODEL_PATH = MODELS_DIR / "character_fallback_mlp.pkl"
    CHAR_FALLBACK_METRICS_PATH = MODELS_DIR / "character_fallback_metrics.json"
    CHAR_FALLBACK_INFO_PATH = MODELS_DIR / "character_fallback_info.json"

    # Mode 4 & 5: Words, Sentences & Paragraphs (CRNN + CTC)
    TEXT_MODEL_PATH = MODELS_DIR / "crnn_text_model.keras"
    TEXT_METRICS_PATH = MODELS_DIR / "text_metrics.json"
    TEXT_INFO_PATH = MODELS_DIR / "text_info.json"
    ALPHANUM_FALLBACK_MODEL_PATH = MODELS_DIR / "alphanum_fallback_mlp.pkl"
    ALPHANUM_FALLBACK_METRICS_PATH = MODELS_DIR / "alphanum_fallback_metrics.json"

    DOCS_SCREENSHOTS_DIR = BASE_DIR.parent / "docs" / "screenshots"

    # Reproducibility & Training Hyperparameters
    RANDOM_SEED = 42
    IMG_HEIGHT = 28
    IMG_WIDTH = 28
    NUM_CLASSES = 10
    BATCH_SIZE = 128
    EPOCHS = 15
    VALIDATION_SPLIT = 0.1
    LEARNING_RATE = 0.001

    # CRNN Text Recognition dimensions & vocabulary
    CRNN_IMG_HEIGHT = 32
    CRNN_IMG_WIDTH = 128
    CRNN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
