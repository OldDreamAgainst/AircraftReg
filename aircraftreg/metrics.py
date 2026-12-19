"""Unified evaluation metrics, Val-Strict threshold locking, and exact McNemar testing.

Implements every metric reported in Tables III--VII and Appendix Tables A-I--A-II:
  - Forced Accuracy (readable images, IoU >= 0.5 & norm() exact match)
  - Total Accuracy under Val-Strict-locked threshold tau_val (Eq. 7)
  - Rejection AUROC (readable vs. rest; readable vs. no-number)
  - Threshold-free AURC and Fixed-Coverage Selective Risk (R@c)
  - Per-image exact McNemar test
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, rankdata


def _auroc_rank(scores: np.ndarray, pos_mask: np.ndarray, neg_mask: np.ndarray) -> Optional[float]:
    n1, n0 = int(pos_mask.sum()), int(neg_mask.sum())
    if n1 == 0 or n0 == 0:
        return None
    x = np.concatenate([scores[pos_mask], scores[neg_mask]])
    ranks = rankdata(x)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pick_val_threshold(
    scores: Sequence[float],
    correct: Sequence[bool],
    types: Sequence[str],
) -> float:
    """Lock tau_val strictly on Val-Strict by maximizing Total Accuracy (lowest-threshold tie-break)."""
    s = np.asarray(scores, dtype=float)
    c = np.asarray(correct, dtype=bool)
    t = np.asarray(types)
    rd = t == "readable"

    finite_vals = sorted(set(float(v) for v in s if math.isfinite(float(v))))
    candidates = finite_vals + [float("inf")]

    best_thr = float("inf")
    best_acc = -1.0
    for thr in candidates:
        acc_mask = s >= thr
        good = np.where(rd, c & acc_mask, ~acc_mask)
        tot = float(good.mean())
        if (tot > best_acc + 1e-12) or (abs(tot - best_acc) <= 1e-12 and thr < best_thr):
            best_acc = tot
            best_thr = thr
    return best_thr


def compute_metrics(
    scores: Sequence[float],
    correct: Sequence[bool],
    types: Sequence[str],
    threshold: float,
) -> Dict[str, Any]:
    """Compute full three-state reading and selective abstention metrics (Eq. 7)."""
    s = np.asarray(scores, dtype=float)
    c = np.asarray(correct, dtype=bool)
    t = np.asarray(types)

    rd = t == "readable"
    ur = t == "unreadable"
    nn = t == "none"
    accepted = s >= threshold
    good = np.where(rd, c & accepted, ~accepted)

    # Threshold-free AURC over all N images (stable descending sort by score)
    order = np.argsort(-s, kind="mergesort")
    is_err = ~(rd & c)
    cum_risk = np.cumsum(is_err[order]) / np.arange(1, len(s) + 1)
    aurc = float(np.mean(cum_risk))

    n_rd = int(rd.sum())
    return {
        "n_total": int(len(s)),
        "n_readable": n_rd,
        "n_unreadable": int(ur.sum()),
        "n_none": int(nn.sum()),
        "threshold": float(threshold) if math.isfinite(threshold) else "inf",
        "forced_correct": int((c & rd).sum()),
        "forced_accuracy": float((c & rd).sum() / max(n_rd, 1)),
        "thr_correct": int((c & rd & accepted).sum()),
        "thr_accuracy": float((c & rd & accepted).sum() / max(n_rd, 1)),
        "total_accuracy": float(good.mean()),
        "auroc_rest": _auroc_rank(s, rd, ur | nn),
        "auroc_none": _auroc_rank(s, rd, nn),
        "aurc": aurc,
        "fp_none": int((accepted & nn).sum()),
        "fp_unreadable": int((accepted & ur).sum()),
        "readable_rejected": int((rd & ~accepted).sum()),
        "readable_saved_errors": int((rd & ~c & ~accepted).sum()),
        "readable_blocked_correct": int((rd & c & ~accepted).sum()),
    }


def fixed_coverage_risks(
    scores: Sequence[float],
    correct: Sequence[bool],
    types: Sequence[str],
    coverages: Iterable[float] = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95),
) -> Dict[str, float]:
    """Compute selective risk R@c (error rate among top-c fraction of images by acceptance score)."""
    s = np.asarray(scores, dtype=float)
    c = np.asarray(correct, dtype=bool)
    t = np.asarray(types)
    rd = t == "readable"
    order = np.argsort(-s, kind="mergesort")
    is_err = (~(rd & c))[order]
    n = len(s)
    out: Dict[str, float] = {}
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        out[f"R@{int(round(cov * 100))}%"] = float(is_err[:k].mean())
    return out


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> Tuple[int, int, float]:
    """Two-sided exact binomial McNemar test between paired per-image correctness indicators.

    Returns:
        (n10_a_only, n01_b_only, exact_p_value).
    """
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    p = float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return n10, n01, p
