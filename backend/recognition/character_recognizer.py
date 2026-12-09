"""Mode 3: Isolated Alphabet Recognition (A-Z, a-z) using EMNIST models."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional, Tuple, Union

import joblib
import numpy as np

from config import Config
from preprocessing.image_processing import (
    encode_preview_data_url,
    extract_hog_pixel_features,
    preprocess_image_input,
)

logger = logging.getLogger(__name__)


class CharacterRecognizer:
    """Loads the EMNIST character classifier once and serves A-Z / a-z predictions."""

    def __init__(self) -> None:
        self._model: Optional[Any] = None
        self._mapping: Dict[int, str] = {}
        self._feature_mode: str = "pixels"
        self._model_type: Optional[str] = None
        self._keras_failed: bool = False

    def load(self) -> Tuple[Optional[Any], Optional[str]]:
        """Load Keras EMNIST CNN or local sklearn EMNIST fallback once."""
        if self._model is not None:
            return self._model, self._model_type

        if Config.CHAR_MODEL_PATH.exists() and not self._keras_failed:
            try:
                import tensorflow as tf

                self._model = tf.keras.models.load_model(Config.CHAR_MODEL_PATH)
                if Config.CHAR_INFO_PATH.exists():
                    with open(Config.CHAR_INFO_PATH, "r", encoding="utf-8") as f:
                        info = json.load(f)
                    self._mapping = {
                        int(k): v for k, v in info.get("label_mapping", {}).items()
                    }
                self._feature_mode = "pixels"
                self._model_type = "keras_cnn"
                logger.info("EMNIST Character CNN loaded.")
                return self._model, self._model_type
            except Exception:
                self._keras_failed = True
                logger.warning("Character Keras CNN unavailable; checking fallback.", exc_info=True)

        if Config.CHAR_FALLBACK_MODEL_PATH.exists():
            try:
                payload = joblib.load(Config.CHAR_FALLBACK_MODEL_PATH)
                self._model = payload["model"]
                self._mapping = {int(k): v for k, v in payload["mapping"].items()}
                self._feature_mode = payload.get("feature_mode", "pixels")
                self._model_type = "sklearn_mlp_fallback"
                logger.info("EMNIST Character sklearn fallback loaded (%s).", self._feature_mode)
                return self._model, self._model_type
            except Exception:
                logger.exception("Failed to load character fallback model.")

        return self._model, self._model_type

    def reset(self) -> None:
        self._model = None
        self._mapping = {}
        self._feature_mode = "pixels"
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

    def predict_tensor(
        self, tensor: np.ndarray, top_k: int = 5
    ) -> Tuple[str, float, list[dict], str]:
        """Classify a (1, 28, 28, 1) character tensor and return top-k predictions."""
        model, model_type = self.load()
        if model is None or model_type is None:
            raise RuntimeError(
                "Character recognition model is not available. Train EMNIST characters first."
            )

        if model_type == "keras_cnn":
            raw_probs = model.predict(tensor, verbose=0)[0]
        elif self._feature_mode == "hog_pixels":
            feats = extract_hog_pixel_features(tensor)
            raw_probs = model.predict_proba(feats)[0]
        else:
            raw_probs = model.predict_proba(tensor.reshape(1, -1))[0]

        probs = [float(p) for p in raw_probs]
        best_idx = int(np.argmax(probs))
        best_char = self._mapping.get(best_idx, "?")
        confidence = round(probs[best_idx] * 100.0, 2)

        top_indices = np.argsort(probs)[::-1][:top_k]
        top_predictions = [
            {
                "label": self._mapping.get(int(idx), "?"),
                "probability": round(probs[int(idx)], 6),
                "percentage": round(probs[int(idx)] * 100.0, 2),
            }
            for idx in top_indices
        ]
        return best_char, confidence, top_predictions, model_type

    def predict(self, image_input: Union[str, bytes]) -> dict:
        """Run preprocessing and inference on an isolated handwritten letter (A-Z, a-z)."""
        tensor, preview_uint8 = preprocess_image_input(image_input)
        best_char, confidence, top_predictions, model_type = self.predict_tensor(tensor)

        return {
            "status": "success",
            "mode": "character",
            "model_type": model_type,
            "predicted_character": best_char,
            "recognized_text": best_char,
            "case_type": "uppercase" if best_char.isupper() else "lowercase",
            "confidence": confidence,
            "top_predictions": top_predictions,
            "preprocessed_image": encode_preview_data_url(preview_uint8),
        }
