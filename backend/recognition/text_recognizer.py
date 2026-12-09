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
    extract_hog_pixel_features,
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

# Visual twins between digits and letters when classified independently in 28x28
DIGIT_TO_LETTER_TWINS: Dict[str, Tuple[str, ...]] = {
    "0": ("O", "o"),
    "1": ("I", "l", "L"),
    "2": ("Z", "z"),
    "5": ("S", "s"),
    "6": ("G",),
    "8": ("B",),
}
LETTER_TO_DIGIT_TWINS: Dict[str, str] = {
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "Z": "2",
    "z": "2",
    "S": "5",
    "s": "5",
    "G": "6",
    "B": "8",
}
CASE_AMBIGUOUS_UPPER = set("CIJKLMOPUVWXYZ") | set("S")
UNAMBIGUOUS_UPPER = set("ABDEFGHNQRT")
UNAMBIGUOUS_LOWER = set("abdefghnqrt")


class TextRecognizer:
    """Recognizes handwritten words, sentences, and multi-line paragraphs."""

    def __init__(self) -> None:
        self._crnn_model: Optional[Any] = None
        self._crnn_failed: bool = False
        self._fallback_model: Optional[Any] = None
        self._fallback_mapping: Dict[int, str] = {}
        self._fallback_char_to_idx: Dict[str, int] = {}
        self._fallback_feature_mode: str = "pixels"
        self._active_type: Optional[str] = None

    def load(self) -> Tuple[Optional[Any], Optional[str]]:
        """Load CRNN+CTC model once, or local EMNIST 62-class segmented fallback."""
        if self._active_type == "crnn_ctc" and self._crnn_model is not None:
            return self._crnn_model, "crnn_ctc"
        if (
            self._active_type == "segmented_emnist_fallback"
            and self._fallback_model is not None
        ):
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
                logger.warning(
                    "CRNN CTC model unavailable; checking segmented EMNIST fallback.",
                    exc_info=True,
                )

        if Config.ALPHANUM_FALLBACK_MODEL_PATH.exists():
            try:
                payload = joblib.load(Config.ALPHANUM_FALLBACK_MODEL_PATH)
                self._fallback_model = payload["model"]
                self._fallback_mapping = {
                    int(k): v for k, v in payload["mapping"].items()
                }
                self._fallback_char_to_idx = {
                    v: int(k) for k, v in self._fallback_mapping.items()
                }
                self._fallback_feature_mode = payload.get("feature_mode", "pixels")
                self._active_type = "segmented_emnist_fallback"
                logger.info(
                    "Segmented EMNIST alphanumeric fallback loaded (%s).",
                    self._fallback_feature_mode,
                )
                return self._fallback_model, "segmented_emnist_fallback"
            except Exception:
                logger.exception("Failed to load alphanumeric fallback model.")

        return None, None

    def reset(self) -> None:
        self._crnn_model = None
        self._crnn_failed = False
        self._fallback_model = None
        self._fallback_mapping = {}
        self._fallback_char_to_idx = {}
        self._fallback_feature_mode = "pixels"
        self._active_type = None

    @property
    def is_loaded(self) -> bool:
        model, _ = self.load()
        return model is not None

    @property
    def model_type(self) -> Optional[str]:
        _, mtype = self.load()
        return mtype

    def _prob_of(self, raw_probs: np.ndarray, ch: str) -> float:
        idx = self._fallback_char_to_idx.get(ch)
        if idx is None or idx >= len(raw_probs):
            return 0.0
        return float(raw_probs[idx])

    def _disambiguate_word(
        self, prob_vectors: List[np.ndarray]
    ) -> Tuple[str, Optional[float]]:
        """Resolve digit/letter twins and case-identical letters using word evidence."""
        if not prob_vectors:
            return "", None

        raw_chars: List[str] = []
        for probs in prob_vectors:
            best_idx = int(np.argmax(probs))
            raw_chars.append(self._fallback_mapping.get(best_idx, "?"))

        alpha_count = sum(1 for ch in raw_chars if ch.isalpha())
        unambig_alpha = sum(
            1
            for ch in raw_chars
            if ch.isalpha() and ch not in LETTER_TO_DIGIT_TWINS
        )
        is_alpha_word = unambig_alpha >= 1 and alpha_count >= max(1, len(raw_chars) // 2)
        is_numeric_word = alpha_count == 0 or (
            len(raw_chars) >= 2 and unambig_alpha == 0 and alpha_count < len(raw_chars)
        )

        # Pass 1: Disambiguate digit-vs-letter twins using genuine model probabilities
        resolved: List[str] = []
        chosen_probs: List[float] = []
        for ch, probs in zip(raw_chars, prob_vectors):
            best_ch = ch
            best_p = self._prob_of(probs, ch)

            if is_alpha_word and ch in DIGIT_TO_LETTER_TWINS:
                twins = DIGIT_TO_LETTER_TWINS[ch]
                twin_total = sum(self._prob_of(probs, t) for t in twins)
                best_twin = max(twins, key=lambda t: self._prob_of(probs, t))
                if twin_total >= max(0.08, 0.25 * best_p):
                    best_ch = best_twin
                    best_p = max(self._prob_of(probs, best_twin), twin_total * 0.65)
            elif is_numeric_word and ch in LETTER_TO_DIGIT_TWINS:
                digit_twin = LETTER_TO_DIGIT_TWINS[ch]
                d_prob = self._prob_of(probs, digit_twin)
                if d_prob >= max(0.10, 0.30 * best_p):
                    best_ch = digit_twin
                    best_p = d_prob

            resolved.append(best_ch)
            chosen_probs.append(max(1e-6, best_p))

        # Pass 2: Align case-ambiguous letters (C, I, O, S, U, V, W, X, Y, Z, etc.)
        if is_alpha_word:
            has_unambig_upper = any(c in UNAMBIGUOUS_UPPER for c in resolved)
            has_unambig_lower = any(c in UNAMBIGUOUS_LOWER for c in resolved)

            if has_unambig_upper and not has_unambig_lower:
                for i, (c, probs) in enumerate(zip(resolved, prob_vectors)):
                    if c.islower() and c.upper() in CASE_AMBIGUOUS_UPPER:
                        p_up = self._prob_of(probs, c.upper())
                        p_lo = self._prob_of(probs, c)
                        if p_up >= 0.20 * max(1e-6, p_lo):
                            resolved[i] = c.upper()
                            chosen_probs[i] = max(chosen_probs[i], p_up)
            elif has_unambig_lower:
                for i, (c, probs) in enumerate(zip(resolved, prob_vectors)):
                    if i > 0 and c.isupper() and c in CASE_AMBIGUOUS_UPPER:
                        p_lo = self._prob_of(probs, c.lower())
                        p_up = self._prob_of(probs, c)
                        if p_lo >= 0.20 * max(1e-6, p_up):
                            resolved[i] = c.lower()
                            chosen_probs[i] = max(chosen_probs[i], p_lo)

        conf = round(float(np.exp(np.mean(np.log(chosen_probs)))) * 100.0, 2)
        return "".join(resolved), min(100.0, conf)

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

        char_crops = segment_characters(word_gray, split_touching=True)
        if not char_crops:
            return "", None

        tensors = np.concatenate(
            [align_foreground_to_28x28(crop)[0] for crop in char_crops], axis=0
        )
        if self._fallback_feature_mode == "hog_pixels":
            feats = extract_hog_pixel_features(tensors)
        else:
            feats = tensors.reshape(len(tensors), -1)

        prob_matrix = model.predict_proba(feats)
        return self._disambiguate_word([prob_matrix[i] for i in range(len(prob_matrix))])

    def predict(
        self,
        image_input: Union[str, bytes],
        text_mode: str = "paragraph",
        use_beam_search: bool = False,
    ) -> dict:
        """Recognize a word, sentence, or multi-line paragraph image."""
        pil_img = decode_image_bytes(image_input)
        gray = flatten_to_grayscale(pil_img)
        # Keep characters upright per bounding box instead of rotating tilted words globally
        fg_gray, _ = extract_foreground(gray, denoise=True, deskew=False)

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
        overall_conf = round(float(np.mean(word_confs)), 2) if word_confs else None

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
