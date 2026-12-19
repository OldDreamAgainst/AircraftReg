"""Core model definitions for Reverse Evidence Bridging (REB) and Parallel ViT-CTC."""

from .reb import PerBox3State, ReverseEvidenceBridge, encode_geometry
from .vit_ctc import CHARS, CTCHead, ParallelViTCTC, greedy_ctc_decode

__all__ = [
    "CHARS",
    "CTCHead",
    "ParallelViTCTC",
    "PerBox3State",
    "ReverseEvidenceBridge",
    "encode_geometry",
    "greedy_ctc_decode",
]
