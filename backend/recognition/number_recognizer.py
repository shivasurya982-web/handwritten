"""Mode 2: Multi-Digit Number Recognition using segmentation + DigitRecognizer."""

from __future__ import annotations

from typing import Union

import numpy as np

from preprocessing.image_processing import (
    EmptyCanvasError,
    align_foreground_to_28x28,
    decode_image_bytes,
    encode_preview_data_url,
    extract_foreground,
    flatten_to_grayscale,
)
from preprocessing.segmentation import segment_characters
from recognition.digit_recognizer import DigitRecognizer


class NumberRecognizer:
    """Segments multi-digit handwriting left-to-right and classifies each digit."""

    def __init__(self, digit_recognizer: DigitRecognizer) -> None:
        self.digit_recognizer = digit_recognizer

    def predict(self, image_input: Union[str, bytes]) -> dict:
        """Recognize an ordered multi-digit handwritten number (e.g., 123, 20261208)."""
        pil_img = decode_image_bytes(image_input)
        gray = flatten_to_grayscale(pil_img)
        fg_gray, _ = extract_foreground(gray, denoise=True, deskew=False)

        crops = segment_characters(fg_gray, split_touching=True)
        if not crops:
            raise EmptyCanvasError("No digits detected in the submitted image.")

        digits_info = []
        prob_scores = []
        model_type = None

        for crop in crops:
            tensor, preview = align_foreground_to_28x28(crop)
            pred_digit, conf, probs, mtype = self.digit_recognizer.predict_tensor(tensor)
            model_type = mtype
            prob_scores.append(max(1e-6, probs[pred_digit]))
            digits_info.append(
                {
                    "digit": pred_digit,
                    "confidence": conf,
                    "preview_image": encode_preview_data_url(preview),
                }
            )

        number_str = "".join(str(item["digit"]) for item in digits_info)
        # Geometric mean of per-digit probabilities preserves genuine multi-digit uncertainty
        overall_confidence = round(
            float(np.exp(np.mean(np.log(prob_scores)))) * 100.0, 2
        )

        return {
            "status": "success",
            "mode": "number",
            "model_type": model_type,
            "recognized_text": number_str,
            "predicted_number": number_str,
            "digit_count": len(digits_info),
            "digits": digits_info,
            "confidence": overall_confidence,
        }
