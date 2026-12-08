"""Integration tests for the Flask REST API and trained MNIST classifier."""

import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

import config
from app import create_app, model_registry
from training.train_fallback import load_mnist_npz


@pytest.fixture(scope="module")
def client():
    model_registry.reset()
    app = create_app({"TESTING": True})
    with app.test_client() as test_client:
        yield test_client


def _image_to_data_url(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["model_type"] in ("keras_cnn", "sklearn_mlp_fallback")
    assert data["metrics_available"] is True


def test_model_info_endpoint(client):
    resp = client.get("/api/model-info")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["input_shape"] == [28, 28, 1]


def test_metrics_endpoint_returns_genuine_evaluation(client):
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["test_samples"] == 10000
    assert 0.95 <= data["test_accuracy"] <= 1.0
    assert len(data["confusion_matrix"]) == 10
    assert len(data["classification_report"]) == 10


def test_predict_missing_image_returns_400(client):
    resp = client.post("/api/predict", json={})
    assert resp.status_code == 400
    assert resp.get_json()["code"] == "MISSING_IMAGE"


def test_predict_empty_canvas_returns_400(client):
    blank = Image.new("RGB", (280, 280), color=(255, 255, 255))
    resp = client.post("/api/predict", json={"image": _image_to_data_url(blank)})
    assert resp.status_code == 400
    assert resp.get_json()["code"] == "EMPTY_CANVAS"


def test_predict_invalid_image_returns_400(client):
    resp = client.post("/api/predict", json={"image": "data:image/png;base64,@@@@"})
    assert resp.status_code == 400
    assert resp.get_json()["code"] == "INVALID_IMAGE"


def test_predict_does_not_leak_local_paths(client):
    resp = client.post("/api/predict", json={"image": "bad"})
    body_text = resp.get_data(as_text=True)
    assert str(config.BASE_DIR) not in body_text
    assert "C:\\" not in body_text


def test_predict_mnist_samples_and_synthetic_digits(client):
    _, _, x_test, y_test = load_mnist_npz()

    correct = 0
    for digit in range(10):
        idx = int(np.where(y_test == digit)[0][0])
        inverted = 255 - x_test[idx]
        canvas_img = Image.fromarray(inverted, mode="L").resize(
            (280, 280), Image.Resampling.BILINEAR
        )
        resp = client.post(
            "/api/predict", json={"image": _image_to_data_url(canvas_img)}
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "success"
        assert 0 <= data["predicted_digit"] <= 9
        assert 0.0 <= data["confidence"] <= 100.0
        assert len(data["probabilities"]) == 10
        prob_sum = sum(item["probability"] for item in data["probabilities"])
        assert abs(prob_sum - 1.0) < 0.01
        if data["predicted_digit"] == digit:
            correct += 1

    assert correct >= 9

    ring = Image.new("RGB", (280, 280), (255, 255, 255))
    draw = ImageDraw.Draw(ring)
    draw.ellipse([70, 50, 210, 230], outline=(0, 0, 0), width=22)
    resp = client.post("/api/predict", json={"image": _image_to_data_url(ring)})
    assert resp.status_code == 200
    assert resp.get_json()["predicted_digit"] == 0
