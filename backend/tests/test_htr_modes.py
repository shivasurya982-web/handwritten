"""Comprehensive tests for HTR OpenCV preprocessing, segmentation, CTC, and Modes 1-5."""

import base64
from io import BytesIO

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app import create_app, model_registry
from preprocessing.image_processing import (
    EmptyCanvasError,
    InvalidImageError,
    extract_foreground,
    fix_emnist_orientation,
    flatten_to_grayscale,
    prepare_crnn_word_image,
)
from preprocessing.segmentation import (
    segment_characters,
    segment_lines,
    segment_words,
)
from recognition.ctc_decoder import (
    compute_cer,
    compute_wer,
    ctc_beam_search_decode,
    ctc_greedy_decode,
)
from training.train_fallback import load_mnist_npz


def _img_to_data_url(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_mnist_sequence(digits_seq: list[int], x_test: np.ndarray, y_test: np.ndarray) -> Image.Image:
    """Compose a multi-digit sequence image from genuine MNIST test digits on white canvas."""
    tile_w = 68
    canvas_w = max(280, len(digits_seq) * tile_w + 40)
    canvas = np.full((120, canvas_w), 255, dtype=np.uint8)
    x_cursor = 20
    for d in digits_seq:
        matches = np.where(y_test == d)[0]
        idx = int(matches[1] if len(matches) > 1 else matches[0])
        glyph = 255 - x_test[idx]
        resized = cv2.resize(glyph, (56, 56), interpolation=cv2.INTER_CUBIC)
        canvas[30:86, x_cursor : x_cursor + 56] = resized
        x_cursor += tile_w
    return Image.fromarray(canvas, mode="L")


@pytest.fixture(scope="module")
def client():
    model_registry.reset()
    app = create_app({"TESTING": True})
    with app.test_client() as test_client:
        yield test_client


def test_fix_emnist_orientation_transposes_correctly():
    sample = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    fixed = fix_emnist_orientation(sample)
    assert np.array_equal(fixed, np.array([[1, 3], [2, 4]], dtype=np.uint8))


def test_extract_foreground_handles_noisy_photo_and_polarity():
    # Simulate uneven light paper background with dark stroke
    rng = np.random.default_rng(7)
    paper = rng.integers(190, 235, size=(120, 120), dtype=np.uint8)
    cv2.line(paper, (60, 20), (60, 100), 20, 10)
    fg, mask = extract_foreground(paper, denoise=True, deskew=False)
    assert mask[0, 0] == 0
    assert mask[50, 60] > 0
    assert fg[50, 60] > 100


def test_prepare_crnn_word_image_shape_and_range():
    fg = np.zeros((60, 200), dtype=np.uint8)
    cv2.putText(fg, "HELLO", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)
    tensor = prepare_crnn_word_image(fg, 32, 128)
    assert tensor.shape == (1, 32, 128, 1)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


def test_line_and_word_segmentation_preserves_multiline_order():
    canvas = np.zeros((180, 420), dtype=np.uint8)
    cv2.putText(canvas, "HELLO WORLD", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 4)
    cv2.putText(canvas, "STUDENT 2026", (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 4)

    lines = segment_lines(canvas)
    assert len(lines) == 2

    words_line1 = segment_words(lines[0])
    words_line2 = segment_words(lines[1])
    assert len(words_line1) == 2
    assert len(words_line2) == 2


def test_ctc_greedy_and_beam_decoders_and_cer_wer():
    charset = "ABC"
    # Blank is index 3
    # Sequence: A, A, blank, B, C -> "ABC"
    probs = np.array(
        [
            [0.90, 0.03, 0.03, 0.04],
            [0.88, 0.04, 0.04, 0.04],
            [0.02, 0.02, 0.02, 0.94],
            [0.02, 0.91, 0.03, 0.04],
            [0.02, 0.03, 0.92, 0.03],
        ],
        dtype=np.float32,
    )
    text_g, conf_g = ctc_greedy_decode(probs, charset)
    text_b, _ = ctc_beam_search_decode(probs, charset, beam_width=3)
    assert text_g == "ABC"
    assert text_b == "ABC"
    assert conf_g > 85.0

    assert compute_cer(["HELLO", "WORLD"], ["HELLO", "WORST"]) == pytest.approx(2 / 10)
    assert compute_wer(["HELLO WORLD"], ["HELLO WORST"]) == pytest.approx(0.5)


def test_health_exposes_all_mode_readiness(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert set(["digit", "number", "character", "word", "text"]).issubset(
        set(data["modes"].keys())
    )
    assert data["modes"]["digit"]["ready"] is True
    assert data["modes"]["number"]["ready"] is True


def test_spa_root_and_unknown_api_route(client):
    r_root = client.get("/")
    assert r_root.status_code == 200
    r_api_404 = client.get("/api/does-not-exist")
    assert r_api_404.status_code == 404
    assert r_api_404.get_json()["code"] == "NOT_FOUND"


def test_predict_digit_endpoint_and_multipart_upload(client):
    ring = Image.new("RGB", (280, 280), (255, 255, 255))
    draw = ImageDraw.Draw(ring)
    draw.ellipse([70, 50, 210, 230], outline=(0, 0, 0), width=22)

    # JSON base64
    resp_json = client.post("/api/predict/digit", json={"image": _img_to_data_url(ring)})
    assert resp_json.status_code == 200
    assert resp_json.get_json()["predicted_digit"] == 0

    # Multipart image upload
    buf = BytesIO()
    ring.save(buf, format="PNG")
    buf.seek(0)
    resp_file = client.post(
        "/api/predict/digit",
        data={"image": (buf, "digit.png")},
        content_type="multipart/form-data",
    )
    assert resp_file.status_code == 200
    assert resp_file.get_json()["predicted_digit"] == 0


def test_predict_number_endpoint_preserves_digit_order(client):
    _, _, x_test, y_test = load_mnist_npz()
    for seq in ([1, 2, 3], [4, 5, 6, 7], [2, 0, 2, 6, 1, 2, 0, 8]):
        img = _render_mnist_sequence(seq, x_test, y_test)
        resp = client.post("/api/predict/number", json={"image": _img_to_data_url(img)})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["mode"] == "number"
        assert data["digit_count"] == len(seq)
        assert data["predicted_number"] == "".join(str(d) for d in seq)


def test_predict_character_and_text_modes_handle_blank_and_valid_inputs(client):
    blank = Image.new("RGB", (400, 200), (255, 255, 255))
    for endpoint in ("/api/predict/number", "/api/predict/character", "/api/predict/text"):
        r_blank = client.post(endpoint, json={"image": _img_to_data_url(blank)})
        assert r_blank.status_code == 400
        assert r_blank.get_json()["code"] == "EMPTY_CANVAS"

        r_bad = client.post(endpoint, json={"image": "not-valid-base64"})
        assert r_bad.status_code == 400
        assert r_bad.get_json()["code"] == "INVALID_IMAGE"

    # If EMNIST character & text models are trained, verify live Mode 3, 4, and 5 inference
    health = client.get("/api/health").get_json()
    if health["modes"]["character"]["ready"]:
        char_img = np.full((280, 280), 255, dtype=np.uint8)
        cv2.putText(char_img, "A", (75, 205), cv2.FONT_HERSHEY_SIMPLEX, 6.0, 0, 18)
        r_char = client.post(
            "/api/predict/character",
            json={"image": _img_to_data_url(Image.fromarray(char_img, mode="L"))},
        )
        assert r_char.status_code == 200
        d_char = r_char.get_json()
        assert d_char["predicted_character"] in ("A", "a")
        assert 0.0 <= d_char["confidence"] <= 100.0

    if health["modes"]["text"]["ready"]:
        # Mode 4: Single word (including uphill-sloped SURYA)
        word_img = np.full((160, 460), 255, dtype=np.uint8)
        cv2.putText(word_img, "HELLO", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 0, 8)
        r_word = client.post(
            "/api/predict/text",
            json={"image": _img_to_data_url(Image.fromarray(word_img, mode="L")), "mode": "word"},
        )
        assert r_word.status_code == 200
        assert len(r_word.get_json()["recognized_text"]) >= 3

        surya_img = np.full((300, 560), 255, dtype=np.uint8)
        for i, ch in enumerate("SURYA"):
            cv2.putText(
                surya_img, ch, (110 + i * 62, 200 - i * 14),
                cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 10,
            )
        r_surya = client.post(
            "/api/predict/text",
            json={"image": _img_to_data_url(Image.fromarray(surya_img, mode="L")), "mode": "paragraph"},
        )
        assert r_surya.status_code == 200
        assert r_surya.get_json()["recognized_text"].upper() == "SURYA"

        # Mode 5: Multi-line paragraph
        para_img = np.full((260, 560), 255, dtype=np.uint8)
        cv2.putText(para_img, "HELLO WORLD", (25, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 6)
        cv2.putText(para_img, "STUDENT 2026", (25, 195), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 0, 6)
        r_para = client.post(
            "/api/predict/text",
            json={"image": _img_to_data_url(Image.fromarray(para_img, mode="L")), "mode": "paragraph"},
        )
        assert r_para.status_code == 200
        d_para = r_para.get_json()
        assert d_para["line_count"] == 2
        assert "\n" in d_para["recognized_text"]
