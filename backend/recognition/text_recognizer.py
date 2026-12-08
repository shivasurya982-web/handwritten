"""Modes 4 & 5: Word, Sentence, and Paragraph Recognition (CRNN+CTC or EMNIST fallback)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np

from config import Config
from preprocessing.image_processing import (
    EmptyCanvasError,
    align_foreground_to_28x28,
    decode_image_bytes,
    extract_foreground,
    flatten_to_grayscale,
    prepare_crnn_word_image,
)
from preprocessing.segmentation import (
    segment_characters,
    segment_lines,
    segment_words,
)
from recognition.ctc_decoder import ctc_beam_search_decode, ctc_greedy_decode

logger = logging.getLogger(__name__)


class TextRecognizer:
    """Recognizes handwritten words, sentences, and multi-line paragraphs."""

    def __init__(self) -> None:
        self._crnn_model: Optional[Any] = None
        self._crnn_failed: bool = False
        self._fallback_model: Optional[Any] = None
        self._fallback_mapping: Dict[int, str] = {}
        self._active_type: Optional[str] = None

    def load(self) -> Tuple[Optional[Any], Optional[str]]:
        """Load CRNN+CTC model once, or local EMNIST 62-class segmented fallback."""
        if self._active_type == "crnn_ctc" and self._crnn_model is not None:
            return self._crnn_model, "crnn_ctc"
        if self._active_type == "segmented_emnist_fallback" and self._fallback_model is not None:
            return self._fallback_model, "segmented_emnist_fallback"

        if Config.TEXT_MODEL_PATH.exists() and not self._crnn_failed:
            try:
                import tensorflow as tf

                self._crnn_model = tf.keras.models.load_model(Config.TEXT_MODEL_PATH)
                self._active_type = "crnn_ctc"
                logger.info("CRNN CTC text model loaded.")
                return self._crnn_model, "crnn_ctc"
            except Exception:
                self._crnn_failed = True
                logger.warning("CRNN CTC model unavailable; checking segmented EMNIST fallback.", exc_info=True)

        if Config.ALPHANUM_FALLBACK_MODEL_PATH.exists():
            try:
                payload = joblib.load(Config.ALPHANUM_FALLBACK_MODEL_PATH)
                self._fallback_model = payload["model"]
                self._fallback_mapping = {
                    int(k): v for k, v in payload["mapping"].items()
                }
                self._active_type = "segmented_emnist_fallback"
                logger.info("Segmented EMNIST alphanumeric fallback loaded for text modes.")
                return self._fallback_model, "segmented_emnist_fallback"
            except Exception:
                logger.exception("Failed to load alphanumeric fallback model.")

        return None, None

    def reset(self) -> None:
        self._crnn_model = None
        self._crnn_failed = False
        self._fallback_model = None
        self._fallback_mapping = {}
        self._active_type = None

    @property
    def is_loaded(self) -> bool:
        model, _ = self.load()
        return model is not None

    @property
    def model_type(self) -> Optional[str]:
        _, mtype = self.load()
        return mtype

    def _recognize_word_crop(
        self, word_gray: np.ndarray, use_beam_search: bool = False
    ) -> Tuple[str, Optional[float]]:
        """Recognize a single word region using CRNN+CTC or segmented EMNIST fallback."""
        model, mtype = self.load()
        if model is None or mtype is None:
            raise RuntimeError(
                "Text recognition model is not available. Train text or character fallback model first."
            )

        if mtype == "crnn_ctc":
            tensor = prepare_crnn_word_image(
                word_gray, Config.CRNN_IMG_HEIGHT, Config.CRNN_IMG_WIDTH
            )
            probs = model.predict(tensor, verbose=0)[0]
            if use_beam_search:
                return ctc_beam_search_decode(probs, Config.CRNN_CHARSET)
            return ctc_greedy_decode(probs, Config.CRNN_CHARSET)

        # Fallback: segment word left-to-right into characters and classify via EMNIST 62-class MLP
        char_crops = segment_characters(word_gray, split_touching=True)
        if not char_crops:
            return "", None

        chars: List[str] = []
        probs_list: List[float] = []
        for crop in char_crops:
            tensor, _ = align_foreground_to_28x28(crop)
            raw_probs = model.predict_proba(tensor.reshape(1, -1))[0]
            best_idx = int(np.argmax(raw_probs))
            chars.append(self._fallback_mapping.get(best_idx, "?"))
            probs_list.append(max(1e-6, float(raw_probs[best_idx])))

        conf = round(float(np.exp(np.mean(np.log(probs_list)))) * 100.0, 2)
        return "".join(chars), conf

    def predict(
        self,
        image_input: Union[str, bytes],
        text_mode: str = "paragraph",
        use_beam_search: bool = False,
    ) -> dict:
        """Recognize a word, sentence, or multi-line paragraph image.

        Args:
            image_input: Base64 data URI or raw image bytes.
            text_mode: 'word' (single word) or 'sentence'/'paragraph' (multi-line).
            use_beam_search: Whether to use beam search for CTC decoding.
        """
        pil_img = decode_image_bytes(image_input)
        gray = flatten_to_grayscale(pil_img)
        fg_gray, _ = extract_foreground(gray, denoise=True, deskew=True)

        _, mtype = self.load()
        if mtype is None:
            raise RuntimeError("No text recognition model is loaded on the server.")

        if text_mode == "word":
            word_text, word_conf = self._recognize_word_crop(
                fg_gray, use_beam_search=use_beam_search
            )
            if not word_text:
                raise EmptyCanvasError("No readable word found in the image.")
            return {
                "status": "success",
                "mode": "word",
                "model_type": mtype,
                "recognized_text": word_text,
                "confidence": word_conf,
                "line_count": 1,
                "word_count": 1,
                "lines": [{"line_index": 0, "text": word_text, "words": [word_text]}],
            }

        lines_crops = segment_lines(fg_gray)
        if not lines_crops:
            raise EmptyCanvasError("No handwriting lines detected in the image.")

        recognized_lines = []
        word_confs: List[float] = []
        total_words = 0

        for line_idx, line_crop in enumerate(lines_crops):
            word_crops = segment_words(line_crop)
            words_text: List[str] = []
            for w_crop in word_crops:
                w_txt, w_conf = self._recognize_word_crop(
                    w_crop, use_beam_search=use_beam_search
                )
                if w_txt:
                    words_text.append(w_txt)
                    total_words += 1
                    if w_conf is not None:
                        word_confs.append(w_conf)

            line_str = " ".join(words_text)
            if line_str:
                recognized_lines.append(
                    {
                        "line_index": line_idx,
                        "text": line_str,
                        "words": words_text,
                    }
                )

        if not recognized_lines:
            raise EmptyCanvasError("Could not recognize text in the submitted image.")

        full_text = "\n".join(item["text"] for item in recognized_lines)
        overall_conf = (
            round(float(np.mean(word_confs)), 2) if word_confs else None
        )

        return {
            "status": "success",
            "mode": text_mode,
            "model_type": mtype,
            "recognized_text": full_text,
            "confidence": overall_conf,
            "line_count": len(recognized_lines),
            "word_count": total_words,
            "lines": recognized_lines,
        }
