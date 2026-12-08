"""Entry point for training the Mode 1 & 2 MNIST Digit CNN."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from training.evaluate import evaluate_model  # noqa: E402
from training.train import train_model  # noqa: E402


def main() -> None:
    train_model()
    evaluate_model()


if __name__ == "__main__":
    main()
