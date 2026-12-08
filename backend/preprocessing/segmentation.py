"""OpenCV line, word, and character segmentation for multi-digit and HTR modes."""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def _find_contiguous_runs(active_mask: np.ndarray, min_gap: int = 1) -> List[Tuple[int, int]]:
    """Return inclusive-exclusive (start, end) intervals where mask is True, bridging tiny gaps."""
    indices = np.where(active_mask)[0]
    if indices.size == 0:
        return []

    runs: List[Tuple[int, int]] = []
    start = int(indices[0])
    prev = int(indices[0])

    for idx in indices[1:]:
        idx_int = int(idx)
        if idx_int - prev <= min_gap:
            prev = idx_int
        else:
            runs.append((start, prev + 1))
            start = idx_int
            prev = idx_int
    runs.append((start, prev + 1))
    return runs


def segment_lines(fg_gray: np.ndarray) -> List[np.ndarray]:
    """Segment a multi-line handwritten image into top-to-bottom line crops.

    Preserves line breaks and merges thin diacritics/dots ('i', 'j') with the
    main line directly below or above them.
    """
    binary = (fg_gray > 20).astype(np.uint8)
    h, w = binary.shape
    if int(binary.sum()) == 0:
        return []

    horiz_proj = binary.sum(axis=1)
    # Ignore isolated 1-2px horizontal speckle rows if the image is tall
    min_row_ink = 2 if w >= 40 and int(horiz_proj.max()) > 4 else 1
    raw_runs = _find_contiguous_runs(horiz_proj >= min_row_ink, min_gap=2)
    if not raw_runs:
        raw_runs = _find_contiguous_runs(horiz_proj > 0, min_gap=2)
    if not raw_runs:
        return []

    heights = [end - start for start, end in raw_runs]
    significant_heights = [lh for lh in heights if lh >= 8]
    median_h = float(np.median(significant_heights)) if significant_heights else float(np.median(heights))

    # Merge short bands (e.g. dots above i/j or t-bars) into adjacent lines
    merged_runs: List[Tuple[int, int]] = []
    for start, end in raw_runs:
        band_h = end - start
        if not merged_runs:
            merged_runs.append((start, end))
            continue

        prev_start, prev_end = merged_runs[-1]
        gap = start - prev_end
        if band_h < max(6, int(0.35 * median_h)) and gap <= max(6, int(0.45 * median_h)):
            merged_runs[-1] = (prev_start, end)
        elif (prev_end - prev_start) < max(6, int(0.35 * median_h)) and gap <= max(6, int(0.45 * median_h)):
            merged_runs[-1] = (prev_start, end)
        else:
            merged_runs.append((start, end))

    lines: List[np.ndarray] = []
    for y0, y1 in merged_runs:
        line_slice = fg_gray[y0:y1, :]
        cols = np.where((line_slice > 20).sum(axis=0) > 0)[0]
        if cols.size == 0:
            continue
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        pad_y = 2
        pad_x = 2
        cy0 = max(0, y0 - pad_y)
        cy1 = min(h, y1 + pad_y)
        cx0 = max(0, x0 - pad_x)
        cx1 = min(w, x1 + pad_x)
        lines.append(fg_gray[cy0:cy1, cx0:cx1])

    return lines


def segment_words(line_gray: np.ndarray) -> List[np.ndarray]:
    """Segment a single horizontal line into left-to-right word crops."""
    binary = (line_gray > 20).astype(np.uint8)
    h, w = binary.shape
    if int(binary.sum()) == 0:
        return []

    vert_proj = binary.sum(axis=0)
    # Bridge tiny 1-2px gaps inside a single character
    glyph_runs = _find_contiguous_runs(vert_proj > 0, min_gap=2)
    if len(glyph_runs) <= 1:
        return [line_gray]

    gaps = [glyph_runs[i + 1][0] - glyph_runs[i][1] for i in range(len(glyph_runs) - 1)]
    if not gaps:
        return [line_gray]

    # Estimate inter-word gap threshold from line height and gap distribution
    sorted_gaps = sorted(gaps)
    small_gaps = [g for g in sorted_gaps if g <= max(4, int(0.28 * h))]
    median_small = float(np.median(small_gaps)) if small_gaps else float(sorted_gaps[0])
    word_gap_threshold = max(int(0.42 * h), int(round(median_small * 2.1)), 10)

    # Also catch clear bimodal jump if someone writes compact words with clear spacing
    if len(sorted_gaps) >= 3:
        max_gap = sorted_gaps[-1]
        if max_gap >= max(8, int(0.32 * h)) and max_gap >= 2.2 * median_small:
            word_gap_threshold = min(word_gap_threshold, max(8, int(round(0.32 * h))))

    word_spans: List[Tuple[int, int]] = []
    cur_start, cur_end = glyph_runs[0]
    for idx, (g_start, g_end) in enumerate(glyph_runs[1:]):
        gap = gaps[idx]
        if gap >= word_gap_threshold:
            word_spans.append((cur_start, cur_end))
            cur_start, cur_end = g_start, g_end
        else:
            cur_end = g_end
    word_spans.append((cur_start, cur_end))

    words: List[np.ndarray] = []
    for x0, x1 in word_spans:
        crop = line_gray[:, max(0, x0 - 2) : min(w, x1 + 2)]
        rows = np.where((crop > 20).sum(axis=1) > 0)[0]
        if rows.size == 0:
            continue
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        words.append(crop[max(0, y0 - 2) : min(h, y1 + 2), :])

    return words


def _split_wide_component(
    component_gray: np.ndarray, bbox: Tuple[int, int, int, int]
) -> List[Tuple[int, int, int, int]]:
    """Split a wide touching-character bbox along a vertical projection valley."""
    x, y, bw, bh = bbox
    if bh < 10 or bw / float(bh) <= 1.28:
        return [bbox]

    sub = (component_gray[y : y + bh, x : x + bw] > 20).astype(np.uint8)
    col_sum = sub.sum(axis=0)
    peak = int(col_sum.max())
    if peak == 0:
        return [bbox]

    left_lim = max(2, int(0.25 * bw))
    right_lim = min(bw - 2, int(0.75 * bw))
    if right_lim <= left_lim:
        return [bbox]

    mid_slice = col_sum[left_lim:right_lim]
    min_val = int(mid_slice.min())
    if min_val <= max(1, int(0.28 * peak)):
        split_offset = left_lim + int(np.argmin(mid_slice))
        left_box = (x, y, split_offset, bh)
        right_box = (x + split_offset, y, bw - split_offset, bh)
        result: List[Tuple[int, int, int, int]] = []
        if left_box[2] >= 2:
            result.extend(_split_wide_component(component_gray, left_box))
        if right_box[2] >= 2:
            result.extend(_split_wide_component(component_gray, right_box))
        return result or [bbox]

    return [bbox]


def segment_characters(
    region_gray: np.ndarray, split_touching: bool = True
) -> List[np.ndarray]:
    """Segment a number or word image into left-to-right individual character crops."""
    binary = (region_gray > 20).astype(np.uint8)
    h, w = binary.shape
    if int(binary.sum()) == 0:
        return []

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_area = max(6, int(0.0005 * h * w))

    boxes: List[Tuple[int, int, int, int]] = []
    for label_idx in range(1, num_labels):
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area or (bw < 2 and bh < 4):
            continue
        boxes.append((x, y, bw, bh))

    if not boxes:
        return []

    # Merge vertically aligned pieces (e.g., dot above 'i'/'j' or broken strokes)
    boxes.sort(key=lambda b: b[0])
    merged: List[Tuple[int, int, int, int]] = []
    for x, y, bw, bh in boxes:
        merged_into_existing = False
        for idx, (mx, my, mbw, mbh) in enumerate(merged):
            overlap_x = min(x + bw, mx + mbw) - max(x, mx)
            min_w = max(1, min(bw, mbw))
            # Merge if significant horizontal overlap (or dot above/below stem)
            if overlap_x >= 0.35 * min_w or (
                overlap_x > 0 and min(bh, mbh) <= 0.45 * max(bh, mbh)
            ):
                nx = min(x, mx)
                ny = min(y, my)
                nx2 = max(x + bw, mx + mbw)
                ny2 = max(y + bh, my + mbh)
                merged[idx] = (nx, ny, nx2 - nx, ny2 - ny)
                merged_into_existing = True
                break
        if not merged_into_existing:
            merged.append((x, y, bw, bh))

    final_boxes: List[Tuple[int, int, int, int]] = []
    for box in merged:
        if split_touching:
            final_boxes.extend(_split_wide_component(region_gray, box))
        else:
            final_boxes.append(box)

    final_boxes.sort(key=lambda b: b[0])

    crops: List[np.ndarray] = []
    for x, y, bw, bh in final_boxes:
        pad = 2
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)
        crop = region_gray[y0:y1, x0:x1]
        if int((crop > 16).sum()) >= 4:
            crops.append(crop)

    return crops
