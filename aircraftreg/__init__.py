"""AircraftReg: Three-State Benchmark & Reverse Evidence Bridging (REB)."""

from .norm import norm, levenshtein, box_iou
from .models.reb import ReverseEvidenceBridge, PerBox3State, encode_geometry
from .models.vit_ctc import CHARS, CTCHead, ParallelViTCTC, greedy_ctc_decode
from .losses import assign_quality_aware_labels, compute_class_weights, reb_joint_loss
from .metrics import (
    compute_metrics,
    fixed_coverage_risks,
    mcnemar_exact,
    pick_val_threshold,
)

__all__ = [
    "CHARS",
    "CTCHead",
    "ParallelViTCTC",
    "PerBox3State",
    "ReverseEvidenceBridge",
    "assign_quality_aware_labels",
    "box_iou",
    "compute_class_weights",
    "compute_metrics",
    "encode_geometry",
    "fixed_coverage_risks",
    "greedy_ctc_decode",
    "levenshtein",
    "mcnemar_exact",
    "norm",
    "pick_val_threshold",
    "reb_joint_loss",
]
