"""Language-prior-free Parallel ViT-CTC Recognizer and Pre-CTC Evidence Extractor.

Pairs the pretrained TrOCR-base-printed ViT encoder (384x384 input, 24x24 patch grid, d=768)
with vertical stride-(2,1) collapse, channel folding (c=384), width upsampling (24 -> 48),
and two 1-D convolutions outputting pre-classifier sequence evidence E_k in R^{48 x 384}
before a 37-way greedy CTC linear head (A-Z, 0-9, blank=0).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CHARS: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
BLANK_IDX: int = 0


def greedy_ctc_decode(logits: torch.Tensor) -> List[Tuple[str, float]]:
    """Greedy CTC decoding returning (decoded_string, mean_emitted_confidence) per sample.

    Args:
        logits: CTC logits of shape [N, T, len(CHARS) + 1] with blank at index 0.
    """
    probs = logits.float().softmax(dim=-1)
    conf, idx = probs.max(dim=-1)
    idx_list = idx.cpu().tolist()
    conf_list = conf.cpu().tolist()
    results: List[Tuple[str, float]] = []
    for seq_i, seq_c in zip(idx_list, conf_list):
        chars: List[str] = []
        confs: List[float] = []
        prev = BLANK_IDX
        for tok, c in zip(seq_i, seq_c):
            if tok != BLANK_IDX and tok != prev:
                chars.append(CHARS[tok - 1])
                confs.append(float(c))
            prev = tok
        mean_c = sum(confs) / len(confs) if confs else 0.0
        results.append(("".join(chars), mean_c))
    return results


class CTCHead(nn.Module):
    """Parallel 2D-to-1D CTC sequence head exposing pre-classifier features E_k [N, 48, 384]."""

    def __init__(self, d: int = 768, c: int = 384, out_len: int = 48) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)

        def _blk(in_c: int, out_c: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0)),
                nn.BatchNorm2d(out_c),
                nn.GELU(),
            )

        self.vert = nn.Sequential(_blk(d, c), _blk(c, c), _blk(c, c))  # 24 -> 12 -> 6 -> 3 rows
        self.fold = nn.Sequential(nn.Conv1d(3 * c, c, kernel_size=1), nn.BatchNorm1d(c), nn.GELU())
        self.out_len = out_len
        self.seq = nn.Sequential(
            nn.Conv1d(c, c, kernel_size=3, padding=1),
            nn.BatchNorm1d(c),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(c, c, kernel_size=3, padding=1),
            nn.BatchNorm1d(c),
            nn.GELU(),
        )
        self.cls = nn.Linear(c, len(CHARS) + 1)

    def forward_features(self, tokens: torch.Tensor) -> torch.Tensor:
        """Extract pre-CTC sequence evidence E_k of shape [N, 48, 384] from ViT patch tokens."""
        x = self.norm(tokens[:, -576:])
        n = x.shape[0]
        x = x.transpose(1, 2).reshape(n, -1, 24, 24)  # [N, 768, 24, 24]
        x = self.vert(x)                              # [N, 384, 3, 24]
        x = self.fold(x.reshape(n, -1, 24))           # [N, 384, 24]
        x = F.interpolate(x, size=self.out_len, mode="linear", align_corners=False)
        return self.seq(x).transpose(1, 2)            # [N, 48, 384]

    def forward(self, tokens: torch.Tensor, return_evidence: bool = False):
        """Return CTC logits [N, 48, 37] (and optionally pre-CTC evidence [N, 48, 384])."""
        evid = self.forward_features(tokens)
        logits = self.cls(evid)
        if return_evidence:
            return logits, evid
        return logits


class ParallelViTCTC(nn.Module):
    """Pretrained TrOCR ViT encoder paired with our parallel CTCHead."""

    def __init__(self, pretrained_name: str = "microsoft/trocr-base-printed", local_files_only: bool = False) -> None:
        super().__init__()
        from transformers import VisionEncoderDecoderModel

        self.enc = VisionEncoderDecoderModel.from_pretrained(
            pretrained_name, local_files_only=local_files_only
        ).encoder
        self.head = CTCHead(self.enc.config.hidden_size)

    def forward(self, pixel_values: torch.Tensor, return_evidence: bool = False):
        tokens = self.enc(pixel_values=pixel_values).last_hidden_state
        return self.head(tokens, return_evidence=return_evidence)
