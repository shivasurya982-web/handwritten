"""OpenCV image preprocessing for digit, character, and text recognition.

Provides consistent preprocessing between training and inference:
- Decoding base64/bytes images safely
- Compositing transparency onto a clean white background
- Grayscale conversion & noise removal
- Polarity normalization (dark ink on light paper -> bright foreground on black)
- Otsu / adaptive thresholding
- Conservative skew correction
- MNIST/EMNIST 28x28 center-of-mass alignment
- CRNN fixed-height (32x128) sequence normalization
"""

from __future__ import annotations

import base64
import binascii
from io import BytesIO
from typing import Tuple, Union

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


class EmptyCanvasError(ValueError):
    """Raised when the submitted canvas or image contains no foreground ink."""


class InvalidImageError(ValueError):
    """Raised when the submitted image payload cannot be decoded or validated."""


def preprocess_mnist_array(images: np.ndarray) -> np.ndarray:
    """Normalize raw uint8 28x28 image arrays to float32 tensors in [0.0, 1.0]."""
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 2:
        arr = np.expand_dims(arr, axis=0)
    arr = np.clip(arr / 255.0, 0.0, 1.0)
    if arr.ndim == 3:
        arr = np.expand_dims(arr, axis=-1)
    return arr


def fix_emnist_orientation(images: np.ndarray) -> np.ndarray:
    """Fix EMNIST's transposed storage orientation to match upright drawings.

    NIST stores EMNIST images transposed (rotated 90 degrees and flipped).
    Transposing the (H, W) axes restores upright orientation matching user canvases.
    """
    arr = np.asarray(images)
    if arr.ndim == 2:
        return np.ascontiguousarray(arr.T)
    if arr.ndim == 3:
        return np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))
    if arr.ndim == 4:
        return np.ascontiguousarray(np.transpose(arr, (0, 2, 1, 3)))
    raise ValueError(f"Unsupported EMNIST array dimensionality: {arr.ndim}")


def decode_image_bytes(image_input: Union[str, bytes]) -> Image.Image:
    """Decode a base64 data URI, raw base64 string, or raw bytes into a PIL Image."""
    if isinstance(image_input, str):
        payload = image_input.strip()
        if not payload:
            raise InvalidImageError("Image payload is empty.")
        if payload.startswith("data:"):
            if "," not in payload:
                raise InvalidImageError("Malformed data URI image payload.")
            header, payload = payload.split(",", 1)
            if ";base64" not in header.lower():
                raise InvalidImageError("Only base64-encoded image data URIs are supported.")
        try:
            raw_bytes = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidImageError("Invalid base64 image encoding.") from exc
    elif isinstance(image_input, (bytes, bytearray)):
        raw_bytes = bytes(image_input)
    else:
        raise InvalidImageError("Unsupported image input type.")

    if not raw_bytes:
        raise InvalidImageError("Decoded image bytes are empty.")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            if img.width <= 0 or img.height <= 0:
                raise InvalidImageError("Image dimensions must be positive.")
            return img.copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("Uploaded data is not a valid image file.") from exc


def flatten_to_grayscale(img: Image.Image) -> np.ndarray:
    """Composite any alpha channel onto white and return grayscale uint8 (H, W)."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(white_bg, rgba).convert("L")
        return np.array(composited, dtype=np.uint8)
    return np.array(img.convert("L"), dtype=np.uint8)


def extract_foreground(
    gray: np.ndarray, denoise: bool = True, deskew: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw grayscale image into clean white-on-black foreground + binary mask.

    Handles both clean digital canvases and noisy uploaded photos (via Otsu vs.
    adaptive thresholding), normalizes polarity, and validates non-empty ink.

    Returns:
        (foreground_gray_uint8, binary_mask_uint8) with black=0 background, white>0 ink.
    """
    if gray.size == 0 or min(gray.shape[:2]) < 2:
        raise InvalidImageError("Image is too small to process.")

    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    border_median = float(np.median(border))
    border_std = float(np.std(border))

    is_light_bg = border_median > 127.0
    is_camera_photo = is_light_bg and (border_median < 245.0 or border_std >= 5.0) and min(gray.shape) >= 64

    if is_camera_photo:
        # Flatten uneven paper shadows using a large morphological closing background estimate
        k_size = max(21, (min(gray.shape) // 10) | 1)
        k_size = min(k_size, 65)
        bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        paper_bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)
        inv = np.clip(paper_bg.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)
        # Boost contrast of faint pen ink relative to flattened paper
        p_max = int(inv.max())
        if p_max > 25:
            inv = np.clip(inv.astype(np.float32) * (255.0 / p_max), 0, 255).astype(np.uint8)
    elif is_light_bg:
        inv = 255 - gray
    else:
        inv = gray.copy()

    # Quick empty check before thresholding
    if int(inv.max()) < 22 or int((inv > 18).sum()) < 6:
        raise EmptyCanvasError("Canvas is empty. Please draw or upload handwriting first.")

    if denoise and is_camera_photo and min(inv.shape) >= 16:
        blurred = cv2.GaussianBlur(inv, (3, 3), 0)
    else:
        blurred = inv

    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Keep anti-aliased stroke shades while removing faint background/shadow noise
    noise_floor = 24 if is_camera_photo else 16
    fg_gray = np.where((binary > 0) & (inv > noise_floor), inv, 0).astype(np.uint8)
    binary = np.where(fg_gray > 0, 255, 0).astype(np.uint8)

    if int((binary > 0).sum()) < 6:
        raise EmptyCanvasError("Canvas is empty. Please draw or upload handwriting first.")

    if deskew:
        fg_gray = deskew_foreground(fg_gray)
        binary = np.where(fg_gray > 16, 255, 0).astype(np.uint8)

    return fg_gray, binary


def deskew_foreground(fg_gray: np.ndarray, max_angle_deg: float = 15.0) -> np.ndarray:
    """Correct mild slant/skew in multi-character lines or uploaded text photos."""
    coords = np.column_stack(np.where(fg_gray > 20))
    if len(coords) < 30:
        return fg_gray

    y_span = int(coords[:, 0].max() - coords[:, 0].min()) + 1
    x_span = int(coords[:, 1].max() - coords[:, 1].min()) + 1
    if x_span < max(24, int(1.3 * y_span)):
        return fg_gray

    pts = coords[:, ::-1].astype(np.float32)  # (x, y)
    (_cx, _cy), (rect_w, rect_h), raw_angle = cv2.minAreaRect(pts)
    # Normalize OpenCV 4.x angle so 0 deg corresponds to horizontal orientation
    angle = float(raw_angle)
    if rect_w < rect_h:
        angle -= 90.0
    if angle > 45.0:
        angle -= 90.0
    elif angle < -45.0:
        angle += 90.0

    if abs(angle) < 1.0 or abs(angle) > max_angle_deg:
        return fg_gray

    h, w = fg_gray.shape
    center = (w / 2.0, h / 2.0)
    # Positive angle in getRotationMatrix2D rotates counter-clockwise to undo tilt
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        fg_gray,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rotated


_HOG_DESCRIPTOR = cv2.HOGDescriptor((28, 28), (14, 14), (7, 7), (7, 7), 9)


def extract_hog_pixel_features(images: np.ndarray) -> np.ndarray:
    """Extract combined [normalized 28x28 pixels (784) + HOG (324)] features."""
    arr = np.asarray(images)
    if arr.ndim == 4:
        arr = arr[..., 0]
    elif arr.ndim == 2:
        arr = np.expand_dims(arr, axis=0)

    if np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.0:
        uint8_imgs = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        float_imgs = arr.astype(np.float32)
    else:
        uint8_imgs = np.clip(arr, 0, 255).astype(np.uint8)
        float_imgs = uint8_imgs.astype(np.float32) / 255.0

    pixels_flat = float_imgs.reshape(len(float_imgs), -1)
    hog_feats = np.array(
        [_HOG_DESCRIPTOR.compute(im) for im in uint8_imgs], dtype=np.float32
    )
    return np.hstack([pixels_flat, hog_feats]).astype(np.float32)


def _shift_image_bilinear(image: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift a 2D image array by (dy, dx) using OpenCV affine warp."""
    h, w = image.shape
    mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        image.astype(np.float32),
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def align_foreground_to_28x28(
    fg_gray: np.ndarray, target_size: int = 28, inner_box: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop tight glyph bbox, resize into 20x20, center by center-of-mass in 28x28.

    Matches the exact MNIST / EMNIST spatial normalization.
    Returns:
        (tensor_1x28x28x1, preview_uint8_28x28)
    """
    coords = np.argwhere(fg_gray > 16)
    if coords.size == 0:
        raise EmptyCanvasError("Region contains no foreground ink.")

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    cropped = fg_gray[y_min : y_max + 1, x_min : x_max + 1]

    crop_h, crop_w = cropped.shape
    if crop_h > crop_w:
        new_h = inner_box
        new_w = max(1, int(round(crop_w * (inner_box / crop_h))))
    else:
        new_w = inner_box
        new_h = max(1, int(round(crop_h * (inner_box / crop_w))))

    interp = cv2.INTER_AREA if max(crop_h, crop_w) > inner_box else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=interp).astype(
        np.float32
    )

    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized

    total_mass = float(canvas.sum())
    if total_mass > 0.0:
        yy, xx = np.indices((target_size, target_size))
        cy = float((yy * canvas).sum() / total_mass)
        cx = float((xx * canvas).sum() / total_mass)
        center = (target_size - 1) / 2.0
        dy = float(np.clip(center - cy, -4.0, 4.0))
        dx = float(np.clip(center - cx, -4.0, 4.0))
        canvas = _shift_image_bilinear(canvas, dy, dx)

    preview_uint8 = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
    tensor = preprocess_mnist_array(preview_uint8)
    return tensor, preview_uint8


def prepare_crnn_word_image(
    fg_gray: np.ndarray, target_height: int = 32, target_width: int = 128
) -> np.ndarray:
    """Crop tight word bbox and resize preserving aspect ratio into (1, 32, 128, 1)."""
    coords = np.argwhere(fg_gray > 16)
    if coords.size == 0:
        raise EmptyCanvasError("Word image is empty.")

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    cropped = fg_gray[y_min : y_max + 1, x_min : x_max + 1]

    h, w = cropped.shape
    scale = target_height / float(h)
    new_w = max(1, min(target_width, int(round(w * scale))))
    interp = cv2.INTER_AREA if h > target_height else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (new_w, target_height), interpolation=interp)

    padded = np.zeros((target_height, target_width), dtype=np.float32)
    padded[:, :new_w] = resized.astype(np.float32) / 255.0
    return np.expand_dims(padded, axis=(0, -1))


def preprocess_pil_image(
    img: Image.Image, target_size: int = 28
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess an isolated digit/character PIL Image into (1, 28, 28, 1) tensor."""
    gray = flatten_to_grayscale(img)
    fg_gray, _ = extract_foreground(gray, denoise=True, deskew=False)
    return align_foreground_to_28x28(fg_gray, target_size=target_size)


def preprocess_image_input(
    image_input: Union[str, bytes],
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode and preprocess an isolated digit/character payload for inference."""
    pil_img = decode_image_bytes(image_input)
    return preprocess_pil_image(pil_img)


def encode_preview_data_url(preview_uint8: np.ndarray) -> str:
    """Encode a uint8 grayscale array into a PNG base64 data URI."""
    img = Image.fromarray(preview_uint8, mode="L")
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
