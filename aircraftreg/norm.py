"""Rule-free string normalization, edit distance, and bounding-box IoU utilities."""

from __future__ import annotations

import re
from typing import Sequence


def norm(value: str) -> str:
    """Shared rule-free string normalizer across all methods: uppercase A-Z and 0-9 only.

    Removes hyphens and whitespace without applying any country-specific ICAO prefix regex.
    """
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def levenshtein(a: str, b: str) -> int:
    """Exact character-level Levenshtein edit distance between two strings."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = row
    return prev[-1]


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-Union between two axis-aligned boxes [x1, y1, x2, y2]."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0
