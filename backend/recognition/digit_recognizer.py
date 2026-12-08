"""Mode 1: Single Digit Recognition (0-9) using MNIST CNN or local fallback."""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple, Union

import joblib
import numpy as np

from config import Config
from preprocessing.image_processing import (
    encode_preview_data_url,
    preprocess_image_input,
)

logger = logging.getLogger(__name__)


class DigitRecognizer:
    """Loads the MNIST digit model once and serves single-digit predictions."""

    def __init__(self) -> None:
        self._model: Optional[Any] = None
        self._model_type: Optional[str] = None
        self._keras_failed: bool = False

    def load(self) -> Tuple[Optional[Any], Optional[str]]:
        """Load the primary Keras CNN or fallback sklearn MLP if not already cached."""
        if self._model is not None:
            return self._model, self._model_type

        if Config.MODEL_PATH.exists() and not self._keras_failed:
            try:
                import tensorflow as tf

                self._model = tf.keras.models.load_model(Config.MODEL_PATH)
                self._model_type = "keras_cnn"
                logger.info("Digit CNN model loaded.")
                return self._model, self._model_type
            except Exception:
                self._keras_failed = True
                logger.warning("Digit Keras CNN unavailable; checking fallback.", exc_info=True)

        if Config.FALLBACK_MODEL_PATH.exists():
            try:
                self._model = joblib.load(Config.FALLBACK_MODEL_PATH)
                self._model_type = "sklearn_mlp_fallback"
                logger.info("Digit sklearn fallback model loaded.")
                return self._model, self._model_type
            except Exception:
                logger.exception("Failed to load digit fallback model.")

        return self._model, self._model_type

    def reset(self) -> None:
        """Clear cached model state."""
        self._model = None
        self._model_type = None
        self._keras_failed = False

    @property
    def is_loaded(self) -> bool:
        model, _ = self.load()
        return model is not None

    @property
    def model_type(self) -> Optional[str]:
        _, mtype = self.load()
        return mtype

    def predict_tensor(self, tensor: np.ndarray) -> Tuple[int, float, list[float], str]:
        """Predict probabilities for a (1, 28, 28, 1) tensor."""
        model, model_type = self.load()
        if model is None or model_type is None:
            raise RuntimeError("Digit recognition model is not available on the server.")

        if model_type == "keras_cnn":
            raw_probs = model.predict(tensor, verbose=0)[0]
        else:
            raw_probs = model.predict_proba(tensor.reshape(1, -1))[0]

        probs = [float(p) for p in raw_probs]
        predicted = int(np.argmax(probs))
        confidence = round(probs[predicted] * 100.0, 2)
        return predicted, confidence, probs, model_type

    def predict(self, image_input: Union[str, bytes]) -> dict:
        """Run full preprocessing and inference on an isolated single-digit image."""
        tensor, preview_uint8 = preprocess_image_input(image_input)
        predicted, confidence, probs, model_type = self.predict_tensor(tensor)

        distribution = [
            {
                "digit": idx,
                "label": str(idx),
                "probability": round(prob, 6),
                "percentage": round(prob * 100.0, 2),
            }
            for idx, prob in enumerate(probs)
        ]

        return {
            "status": "success",
            "mode": "digit",
            "model_type": model_type,
            "predicted_digit": predicted,
            "recognized_text": str(predicted),
            "confidence": confidence,
            "probabilities": distribution,
            "preprocessed_image": encode_preview_data_url(preview_uint8),
        }
