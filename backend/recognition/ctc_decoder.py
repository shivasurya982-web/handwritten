"""CTC greedy/beam decoding and genuine CER/WER evaluation metrics."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


def ctc_greedy_decode(probs: np.ndarray, charset: str) -> Tuple[str, float]:
    """Decode (T, C) softmax probabilities via CTC greedy collapsing.

    Assumes index len(charset) is the CTC blank token.
    Returns (decoded_text, mean_selected_confidence_pct).
    """
    blank_idx = len(charset)
    best_path = np.argmax(probs, axis=-1)
    max_probs = np.max(probs, axis=-1)

    chars: List[str] = []
    confidences: List[float] = []
    prev_idx = -1

    for t, idx in enumerate(best_path):
        idx_int = int(idx)
        if idx_int != blank_idx and idx_int != prev_idx:
            if 0 <= idx_int < len(charset):
                chars.append(charset[idx_int])
                confidences.append(float(max_probs[t]))
        prev_idx = idx_int

    if not confidences:
        return "", 0.0
    mean_conf = round(float(np.mean(confidences)) * 100.0, 2)
    return "".join(chars), mean_conf


def _log_sum_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def ctc_beam_search_decode(
    probs: np.ndarray, charset: str, beam_width: int = 5
) -> Tuple[str, float]:
    """Prefix beam search CTC decoder operating in log probability space."""
    blank_idx = len(charset)
    log_probs = np.log(np.clip(probs, 1e-12, 1.0))

    # Map prefix tuple -> (log_p_blank, log_p_non_blank)
    beam: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(log_probs.shape[0]):
        next_beam: Dict[Tuple[int, ...], Tuple[float, float]] = {}

        top_classes = np.argsort(log_probs[t])[::-1][: max(beam_width + 2, 8)]
        for prefix, (p_b, p_nb) in beam.items():
            p_total = _log_sum_exp(p_b, p_nb)

            for c_idx in top_classes:
                c = int(c_idx)
                lp = float(log_probs[t, c])

                if c == blank_idx:
                    nb_b, nb_nb = next_beam.get(prefix, (-math.inf, -math.inf))
                    next_beam[prefix] = (_log_sum_exp(nb_b, p_total + lp), nb_nb)
                    continue

                last_char = prefix[-1] if prefix else None
                if c == last_char:
                    # Extending same prefix requires passing through blank
                    nb_b, nb_nb = next_beam.get(prefix, (-math.inf, -math.inf))
                    next_beam[prefix] = (nb_b, _log_sum_exp(nb_nb, p_nb + lp))

                    new_prefix = prefix + (c,)
                    nb_b2, nb_nb2 = next_beam.get(new_prefix, (-math.inf, -math.inf))
                    next_beam[new_prefix] = (nb_b2, _log_sum_exp(nb_nb2, p_b + lp))
                else:
                    new_prefix = prefix + (c,)
                    nb_b2, nb_nb2 = next_beam.get(new_prefix, (-math.inf, -math.inf))
                    next_beam[new_prefix] = (nb_b2, _log_sum_exp(nb_nb2, p_total + lp))

        sorted_beam = sorted(
            next_beam.items(),
            key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_width]
        beam = dict(sorted_beam)

    best_prefix, (best_b, best_nb) = max(
        beam.items(), key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1])
    )
    best_text = "".join(charset[i] for i in best_prefix if 0 <= i < len(charset))
    total_log_p = _log_sum_exp(best_b, best_nb)
    # Approximate per-frame confidence from sequence log probability normalized by frames
    seq_conf = round(float(math.exp(total_log_p / max(1, len(best_prefix) + 2))) * 100.0, 2)
    return best_text, min(100.0, max(0.0, seq_conf))


def levenshtein_distance(seq_a: Sequence, seq_b: Sequence) -> int:
    """Compute Levenshtein edit distance between two character or token sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        curr = [i] + [0] * len_b
        for j in range(1, len_b + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[len_b]


def compute_cer(predictions: List[str], references: List[str]) -> float:
    """Compute Character Error Rate (CER) across a dataset."""
    total_edits = 0
    total_chars = 0
    for pred, ref in zip(predictions, references):
        total_edits += levenshtein_distance(list(pred), list(ref))
        total_chars += max(1, len(ref))
    return float(total_edits / max(1, total_chars))


def compute_wer(predictions: List[str], references: List[str]) -> float:
    """Compute Word Error Rate (WER) across a dataset."""
    total_edits = 0
    total_words = 0
    for pred, ref in zip(predictions, references):
        pred_words = pred.split()
        ref_words = ref.split()
        total_edits += levenshtein_distance(pred_words, ref_words)
        total_words += max(1, len(ref_words))
    return float(total_edits / max(1, total_words))
