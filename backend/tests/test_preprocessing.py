"""Unit tests for backend/utils/preprocessing.py."""

import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from utils.preprocessing import (
    EmptyCanvasError,
    InvalidImageError,
    preprocess_image_input,
    preprocess_mnist_array,
)


def _pil_to_data_url(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def test_preprocess_mnist_array_normalizes_range_and_shape():
    raw = np.array([[[0, 255], [128, 64]]], dtype=np.uint8)
    padded = np.zeros((1, 28, 28), dtype=np.uint8)
    padded[0, :2, :2] = raw[0]
    tensor = preprocess_mnist_array(padded)
    assert tensor.shape == (1, 28, 28, 1)
    assert tensor.dtype == np.float32
    assert np.isclose(tensor[0, 0, 1, 0], 1.0)
    assert np.isclose(tensor[0, 0, 0, 0], 0.0)


def test_empty_white_canvas_raises_empty_canvas_error():
    blank = Image.new("RGB", (280, 280), color=(255, 255, 255))
    with pytest.raises(EmptyCanvasError):
        preprocess_image_input(_pil_to_data_url(blank))


def test_transparent_canvas_raises_empty_canvas_error():
    blank_rgba = Image.new("RGBA", (280, 280), color=(255, 255, 255, 0))
    with pytest.raises(EmptyCanvasError):
        preprocess_image_input(_pil_to_data_url(blank_rgba))


def test_invalid_base64_raises_invalid_image_error():
    with pytest.raises(InvalidImageError):
        preprocess_image_input("data:image/png;base64,not_valid_base64!!!")


def test_non_image_bytes_raises_invalid_image_error():
    bad_b64 = base64.b64encode(b"plain text not an image").decode("ascii")
    with pytest.raises(InvalidImageError):
        preprocess_image_input(f"data:image/png;base64,{bad_b64}")


def test_drawn_digit_is_inverted_centered_and_normalized():
    # White canvas with off-center black vertical stroke ("1")
    canvas = Image.new("RGB", (280, 280), color=(255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.line([(40, 30), (40, 210)], fill=(0, 0, 0), width=18)

    tensor, preview = preprocess_image_input(_pil_to_data_url(canvas))
    assert tensor.shape == (1, 28, 28, 1)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0
    # Corners must be dark background (0) after inversion
    assert preview[0, 0] == 0
    assert preview[-1, -1] == 0
    # Center should contain bright digit stroke
    assert preview[10:18, 10:18].max() > 150
