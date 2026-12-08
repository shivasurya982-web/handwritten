"""Official NIST EMNIST IDX loader with orientation and label-mapping handling."""

from __future__ import annotations

import gzip
import struct
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import requests

from config import Config
from preprocessing.image_processing import fix_emnist_orientation

EMNIST_GZIP_ZIP_URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"

BYCLASS_FILES = [
    "gzip/emnist-byclass-train-images-idx3-ubyte.gz",
    "gzip/emnist-byclass-train-labels-idx1-ubyte.gz",
    "gzip/emnist-byclass-test-images-idx3-ubyte.gz",
    "gzip/emnist-byclass-test-labels-idx1-ubyte.gz",
    "gzip/emnist-byclass-mapping.txt",
]


def _read_idx_images_gz(path: Path) -> np.ndarray:
    """Parse IDX3 ubyte gzip image archive into (N, 28, 28) uint8 array."""
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected IDX3 magic number {magic} in {path.name}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(count, rows, cols)


def _read_idx_labels_gz(path: Path) -> np.ndarray:
    """Parse IDX1 ubyte gzip label archive into (N,) uint8 array."""
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected IDX1 magic number {magic} in {path.name}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(count)


def parse_emnist_mapping(mapping_path: Path) -> Dict[int, str]:
    """Parse EMNIST mapping file (class_id -> ASCII code -> character)."""
    mapping: Dict[int, str] = {}
    with open(mapping_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                class_id = int(parts[0])
                ascii_code = int(parts[1])
                mapping[class_id] = chr(ascii_code)
    return mapping


def ensure_emnist_byclass_downloaded() -> Path:
    """Download and extract official EMNIST ByClass IDX files if not already cached."""
    Config.EMNIST_DIR.mkdir(parents=True, exist_ok=True)
    expected = [Config.EMNIST_DIR / Path(p).name for p in BYCLASS_FILES]
    if all(p.exists() for p in expected):
        return Config.EMNIST_DIR

    zip_path = Config.EMNIST_DIR / "emnist_gzip.zip"
    if not zip_path.exists():
        print("Downloading official NIST EMNIST archive (gzip.zip)...")
        headers = {"User-Agent": "Mozilla/5.0"}
        with requests.get(
            EMNIST_GZIP_ZIP_URL, headers=headers, stream=True, timeout=60
        ) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            with open(zip_path, "wb") as out:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        out.write(chunk)
                        downloaded += len(chunk)
                        if total > 0 and downloaded % (25 * 1024 * 1024) < len(chunk):
                            pct = (downloaded / total) * 100.0
                            print(f"  EMNIST download progress: {pct:.1f}%", flush=True)

    print("Extracting emnist-byclass split...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in BYCLASS_FILES:
            target_path = Config.EMNIST_DIR / Path(member).name
            with zf.open(member) as src, open(target_path, "wb") as dst:
                dst.write(src.read())

    # Remove the large outer zip after extracting the needed split
    zip_path.unlink(missing_ok=True)
    return Config.EMNIST_DIR


def load_emnist_byclass(
    letters_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, str]]:
    """Load EMNIST ByClass with corrected upright orientation and character mapping.

    Args:
        letters_only: If True, filter out digits (0-9) and remap the 52 English
            alphabet classes (A-Z, a-z) to indices 0..51.

    Returns:
        (x_train, y_train, x_test, y_test, index_to_char)
    """
    emnist_dir = ensure_emnist_byclass_downloaded()
    raw_mapping = parse_emnist_mapping(emnist_dir / "emnist-byclass-mapping.txt")

    x_train = fix_emnist_orientation(
        _read_idx_images_gz(emnist_dir / "emnist-byclass-train-images-idx3-ubyte.gz")
    )
    y_train = _read_idx_labels_gz(
        emnist_dir / "emnist-byclass-train-labels-idx1-ubyte.gz"
    )
    x_test = fix_emnist_orientation(
        _read_idx_images_gz(emnist_dir / "emnist-byclass-test-images-idx3-ubyte.gz")
    )
    y_test = _read_idx_labels_gz(
        emnist_dir / "emnist-byclass-test-labels-idx1-ubyte.gz"
    )

    if letters_only:
        # In EMNIST ByClass: 0-9 are digits, 10-35 are A-Z, 36-61 are a-z
        train_mask = y_train >= 10
        test_mask = y_test >= 10
        x_train = x_train[train_mask]
        y_train = (y_train[train_mask] - 10).astype(np.int32)
        x_test = x_test[test_mask]
        y_test = (y_test[test_mask] - 10).astype(np.int32)
        mapping = {k - 10: v for k, v in raw_mapping.items() if k >= 10}
        return x_train, y_train, x_test, y_test, mapping

    return x_train, y_train.astype(np.int32), x_test, y_test.astype(np.int32), raw_mapping
