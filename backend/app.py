"""Flask REST API for the Complete Handwritten Digit & Text Recognition System."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from config import BASE_DIR, Config
from preprocessing.image_processing import EmptyCanvasError, InvalidImageError
from recognition.character_recognizer import CharacterRecognizer
from recognition.digit_recognizer import DigitRecognizer
from recognition.number_recognizer import NumberRecognizer
from recognition.text_recognizer import TextRecognizer

logger = logging.getLogger(__name__)


class RecognizerHub:
    """Holds all preloaded recognizer instances (loaded once at app startup)."""

    def __init__(self) -> None:
        self.digit = DigitRecognizer()
        self.number = NumberRecognizer(self.digit)
        self.character = CharacterRecognizer()
        self.text = TextRecognizer()

    def load_all(self) -> None:
        self.digit.load()
        self.character.load()
        self.text.load()

    def reset(self) -> None:
        self.digit.reset()
        self.character.reset()
        self.text.reset()


model_registry = RecognizerHub()


def _load_json_artifact(path) -> Optional[dict]:
    """Safely load a JSON artifact if it exists."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        logger.exception("Failed to read JSON artifact.")
        return None


def _extract_image_payload() -> Tuple[Optional[object], dict]:
    """Extract image bytes/base64 and optional metadata from JSON or multipart request."""
    if "image" in request.files:
        uploaded = request.files["image"]
        return uploaded.read(), dict(request.form)
    if request.is_json:
        body = request.get_json(silent=True)
        if isinstance(body, dict):
            return body.get("image"), body
    return None, {}


def _run_prediction(handler):
    """Shared validation and error-handling wrapper for all /api/predict* routes."""
    image_payload, extra_params = _extract_image_payload()
    if image_payload is None:
        return jsonify(
            {
                "error": "Missing 'image' field in JSON body or multipart form upload.",
                "code": "MISSING_IMAGE",
            }
        ), 400

    try:
        result = handler(image_payload, extra_params)
        return jsonify(result), 200
    except EmptyCanvasError as exc:
        return jsonify({"error": str(exc), "code": "EMPTY_CANVAS"}), 400
    except InvalidImageError as exc:
        return jsonify({"error": str(exc), "code": "INVALID_IMAGE"}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc), "code": "MODEL_UNAVAILABLE"}), 503
    except Exception:
        logger.exception("Unexpected inference error.")
        return jsonify(
            {"error": "Could not recognize handwriting in the submitted image.", "code": "INFERENCE_ERROR"}
        ), 500


def create_app(test_config: Optional[dict] = None) -> Flask:
    """Create and configure the Flask application and preload all trained models."""
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    CORS(
        app,
        resources={r"/api/*": {"origins": app.config["CORS_ORIGINS"]}},
    )

    # Load trained models once at startup instead of per request
    model_registry.load_all()

    @app.get("/api/health")
    def health_check():
        digit_ready = model_registry.digit.is_loaded
        char_ready = model_registry.character.is_loaded
        text_ready = model_registry.text.is_loaded
        metrics_available = any(
            p.exists()
            for p in (
                Config.METRICS_PATH,
                Config.FALLBACK_METRICS_PATH,
                Config.CHAR_METRICS_PATH,
                Config.CHAR_FALLBACK_METRICS_PATH,
                Config.TEXT_METRICS_PATH,
            )
        )
        return jsonify(
            {
                "status": "healthy",
                "service": "handwritten-text-recognizer-api",
                "model_loaded": digit_ready,
                "model_type": model_registry.digit.model_type,
                "metrics_available": metrics_available,
                "modes": {
                    "digit": {
                        "ready": digit_ready,
                        "model_type": model_registry.digit.model_type,
                    },
                    "number": {
                        "ready": digit_ready,
                        "model_type": model_registry.digit.model_type,
                    },
                    "character": {
                        "ready": char_ready,
                        "model_type": model_registry.character.model_type,
                    },
                    "word": {
                        "ready": text_ready,
                        "model_type": model_registry.text.model_type,
                    },
                    "text": {
                        "ready": text_ready,
                        "model_type": model_registry.text.model_type,
                    },
                },
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        ), 200

    @app.get("/api/model-info")
    def get_model_info():
        digit_info = (
            _load_json_artifact(Config.MODEL_INFO_PATH)
            if model_registry.digit.model_type == "keras_cnn"
            else _load_json_artifact(Config.FALLBACK_INFO_PATH)
        )
        char_info = (
            _load_json_artifact(Config.CHAR_INFO_PATH)
            if model_registry.character.model_type == "keras_cnn"
            else _load_json_artifact(Config.CHAR_FALLBACK_INFO_PATH)
        )
        text_info = _load_json_artifact(Config.TEXT_INFO_PATH)

        if digit_info is None and not model_registry.digit.is_loaded:
            return jsonify(
                {
                    "error": "Model information is unavailable because no trained model was found.",
                    "code": "MODEL_UNAVAILABLE",
                }
            ), 503

        base_info = dict(digit_info) if digit_info else {
            "model_name": "digit_recognizer",
            "model_type": model_registry.digit.model_type,
            "input_shape": [Config.IMG_HEIGHT, Config.IMG_WIDTH, 1],
            "num_classes": Config.NUM_CLASSES,
        }
        base_info.setdefault("input_shape", [Config.IMG_HEIGHT, Config.IMG_WIDTH, 1])
        base_info["models"] = {
            "digit": digit_info,
            "character": char_info,
            "text": text_info,
        }
        return jsonify(base_info), 200

    @app.get("/api/metrics")
    def get_metrics():
        digit_metrics = (
            _load_json_artifact(Config.METRICS_PATH)
            if model_registry.digit.model_type == "keras_cnn"
            else _load_json_artifact(Config.FALLBACK_METRICS_PATH)
        ) or _load_json_artifact(Config.FALLBACK_METRICS_PATH)

        char_metrics = (
            _load_json_artifact(Config.CHAR_METRICS_PATH)
            or _load_json_artifact(Config.CHAR_FALLBACK_METRICS_PATH)
        )
        text_metrics = (
            _load_json_artifact(Config.TEXT_METRICS_PATH)
            or _load_json_artifact(Config.ALPHANUM_FALLBACK_METRICS_PATH)
        )

        if digit_metrics is None and char_metrics is None and text_metrics is None:
            return jsonify(
                {
                    "error": "Evaluation metrics are not available yet. Run training first.",
                    "code": "METRICS_UNAVAILABLE",
                }
            ), 404

        payload = dict(digit_metrics) if digit_metrics else {}
        payload["by_mode"] = {
            "digit": digit_metrics,
            "character": char_metrics,
            "text": text_metrics,
        }
        return jsonify(payload), 200

    # Preserved legacy endpoint for Mode 1 (Single Digit)
    @app.post("/api/predict")
    @app.post("/api/predict/digit")
    def predict_digit():
        return _run_prediction(lambda img, _p: model_registry.digit.predict(img))

    # Mode 2: Multi-Digit Number Recognition
    @app.post("/api/predict/number")
    def predict_number():
        return _run_prediction(lambda img, _p: model_registry.number.predict(img))

    # Mode 3: Isolated English Alphabet Recognition (A-Z, a-z)
    @app.post("/api/predict/character")
    def predict_character():
        return _run_prediction(lambda img, _p: model_registry.character.predict(img))

    # Modes 4 & 5: Word, Sentence & Paragraph Recognition
    @app.post("/api/predict/text")
    def predict_text():
        def _handle_text(img, params):
            requested_mode = str(params.get("mode", "paragraph")).lower()
            if requested_mode not in ("word", "sentence", "paragraph"):
                requested_mode = "paragraph"
            beam_flag = str(params.get("beam_search", "false")).lower() == "true"
            return model_registry.text.predict(
                img, text_mode=requested_mode, use_beam_search=beam_flag
            )

        return _run_prediction(_handle_text)

    FRONTEND_DIST_DIR = BASE_DIR.parent / "frontend" / "dist"

    @app.get("/")
    def serve_spa_index():
        if FRONTEND_DIST_DIR.exists() and (FRONTEND_DIST_DIR / "index.html").exists():
            return send_from_directory(FRONTEND_DIST_DIR, "index.html")
        return jsonify(
            {
                "service": "handwritten-text-recognizer-api",
                "status": "running",
                "health": "/api/health",
            }
        ), 200

    @app.get("/<path:asset_path>")
    def serve_spa_assets(asset_path: str):
        if asset_path.startswith("api/"):
            return jsonify({"error": "Endpoint not found.", "code": "NOT_FOUND"}), 404
        if FRONTEND_DIST_DIR.exists():
            dist_root = FRONTEND_DIST_DIR.resolve()
            candidate = (dist_root / asset_path).resolve()
            if candidate.is_relative_to(dist_root) and candidate.is_file():
                return send_from_directory(dist_root, asset_path)
            if (dist_root / "index.html").exists():
                return send_from_directory(dist_root, "index.html")
        return jsonify({"error": "Endpoint not found.", "code": "NOT_FOUND"}), 404

    @app.errorhandler(404)
    def handle_not_found(_err):
        return jsonify({"error": "Endpoint not found.", "code": "NOT_FOUND"}), 404

    @app.errorhandler(405)
    def handle_method_not_allowed(_err):
        return jsonify(
            {"error": "HTTP method not allowed.", "code": "METHOD_NOT_ALLOWED"}
        ), 405

    @app.errorhandler(413)
    def handle_payload_too_large(_err):
        return jsonify(
            {
                "error": "Uploaded image exceeds maximum allowed size.",
                "code": "PAYLOAD_TOO_LARGE",
            }
        ), 413

    @app.errorhandler(500)
    def handle_internal_error(_err):
        return jsonify(
            {"error": "An internal server error occurred.", "code": "INTERNAL_ERROR"}
        ), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
    )
