"""Reverse Evidence Bridging (REB) and parameter-matched per-box ablation heads.

Matches Section III-C (Eq. 1--5) verbatim:
  - ReverseEvidenceBridge (Ours Full): 1,749,508 trainable parameters.
    Two alternating [ECA -> FFN -> Concat [REJ] -> LSA (no post-LSA FFN) -> Split] layers.
  - PerBox3State (Variants A & B): 1,746,947 / 1,746,948 trainable parameters.
    Strictly per-box independent 3-state classifier (zero cross-candidate interaction).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


def encode_geometry(
    det_scores: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    w: torch.Tensor,
    h: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Compute the 6-D normalized geometry and detection log-odds descriptor g_k (Eq. 1).

    Args:
        det_scores: Sigmoid detection confidences in [0, 1], shape [..., K].
        cx, cy, w, h: Normalized box center and size in (0, 1], shape [..., K].

    Returns:
        Tensor of shape [..., K, 6]:
            [logit(s_det), log(w), log(h), cx, cy, log(w / h)].
    """
    s = det_scores.clamp(eps, 1.0 - eps)
    w_c = w.clamp(min=eps)
    h_c = h.clamp(min=eps)
    return torch.stack(
        [
            torch.logit(s),
            w_c.log(),
            h_c.log(),
            cx,
            cy,
            (w_c / h_c).log(),
        ],
        dim=-1,
    )


class ReverseEvidenceBridge(nn.Module):
    """Reverse Evidence Bridging (REB) decision head over frozen RT-DETRv2 & ViT-CTC.

    Architecture (d=256, rd=384, heads=8, layers=2, FFN width=512, GELU, Post-LN):
      1. Geometry injection: q_k^(0) = q_k + phi_geo(g_k)
      2. Evidence projection: T_k = LayerNorm(Linear(E_k)) in R^{48 x 256}
      3. For each layer l in {1, 2}:
         - Stage 1 (per-candidate): ECA over 48 CTC steps + Post-LN -> FFN (2d) + Post-LN
         - Stage 2 (list-level): Concat learnable [REJ] -> (K+1)-way LSA + Post-LN (no post-LSA FFN)
      4. Linear heads: 3-state candidate logits l_k in R^3 and rejection logit z_rej in R.
    """

    def __init__(
        self,
        d: int = 256,
        rd: int = 384,
        heads: int = 8,
        layers: int = 2,
        use_evidence: bool = True,
    ) -> None:
        super().__init__()
        self.use_evidence = use_evidence
        self.geo = nn.Sequential(nn.Linear(6, d), nn.ReLU(), nn.Linear(d, d))
        self.tok = nn.Sequential(nn.Linear(rd, d), nn.LayerNorm(d))
        self.rej = nn.Parameter(torch.zeros(1, 1, d))
        self.cross = nn.ModuleList(
            [nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)]
        )
        self.self_ = nn.ModuleList(
            [nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)]
        )
        self.ffn = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
                for _ in range(layers)
            ]
        )
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n3 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.cls3 = nn.Linear(d, 3)
        self.rej_out = nn.Linear(d, 1)

    def forward(
        self,
        q: torch.Tensor,
        tok: torch.Tensor,
        geom: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            q: Frozen detector queries [B, K, 256].
            tok: Frozen pre-CTC recognition features E_k [B, K, 48, 384].
            geom: Normalized geometry + detection log-odds [B, K, 6].
            valid: Optional boolean validity mask [B, K] (True = valid candidate).

        Returns:
            logits_3state: Per-candidate 3-state logits [B, K, 3] (readable, unreadable, not-reg).
            z_rej: Image-level rejection logit [B].
        """
        B, K, _ = q.shape
        if valid is None:
            valid = torch.ones(B, K, dtype=torch.bool, device=q.device)

        x = q + self.geo(geom)
        t = self.tok(tok).reshape(B * K, tok.shape[2], -1) if self.use_evidence else None
        r = self.rej.expand(B, 1, -1)
        pad = torch.cat([~valid, torch.zeros(B, 1, dtype=torch.bool, device=q.device)], dim=1)

        for l in range(len(self.cross)):
            if self.use_evidence:
                xc = x.reshape(B * K, 1, -1)
                xc = self.n1[l](xc + self.cross[l](xc, t, t, need_weights=False)[0])
                x = xc.reshape(B, K, -1)
            x = self.n2[l](x + self.ffn[l](x))
            z = torch.cat([x, r], dim=1)
            z = self.n3[l](z + self.self_[l](z, z, z, key_padding_mask=pad, need_weights=False)[0])
            x, r = z[:, :K], z[:, K:]

        return self.cls3(x), self.rej_out(r)[:, 0, 0]

    @torch.no_grad()
    def select_and_score(
        self,
        q: torch.Tensor,
        tok: torch.Tensor,
        geom: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Online two-action inference readout (Eq. 5): k_hat = argmax z_k, s_acc = z_{k_hat} - z_rej."""
        logits_3state, z_rej = self.forward(q, tok, geom, valid=valid)
        z_read = logits_3state[..., 0]
        if valid is not None:
            z_read = z_read.masked_fill(~valid, -1e9)
        k_hat = z_read.argmax(dim=1)
        s_acc = z_read.gather(1, k_hat[:, None])[:, 0] - z_rej
        return k_hat, s_acc


class PerBox3State(nn.Module):
    """Parameter-matched strictly per-box independent 3-state control (Variants A & B).

    Removes all cross-candidate List Self-Attention and dynamic [REJ] interaction while matching
    the ~1.75M parameter budget (ffn_mult=4 -> 1,746,947 params; +1 scalar b_rej for Variant B).
    """

    def __init__(
        self,
        d: int = 256,
        rd: int = 384,
        heads: int = 8,
        layers: int = 2,
        ffn_mult: int = 4,
        with_static_rej: bool = False,
    ) -> None:
        super().__init__()
        self.geo = nn.Sequential(nn.Linear(6, d), nn.ReLU(), nn.Linear(d, d))
        self.tok = nn.Sequential(nn.Linear(rd, d), nn.LayerNorm(d))
        self.cross = nn.ModuleList(
            [nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)]
        )
        self.ffn = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))
                for _ in range(layers)
            ]
        )
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.cls3 = nn.Linear(d, 3)
        self.with_static_rej = with_static_rej
        if with_static_rej:
            self.b_rej = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        q: torch.Tensor,
        tok: torch.Tensor,
        geom: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        del valid  # Strictly independent per candidate.
        B, K, _ = q.shape
        x = (q + self.geo(geom)).reshape(B * K, 1, -1)
        t = self.tok(tok).reshape(B * K, tok.shape[2], -1)
        for l in range(len(self.cross)):
            x = self.n1[l](x + self.cross[l](x, t, t, need_weights=False)[0])
            x = self.n2[l](x + self.ffn[l](x))
        logits_3state = self.cls3(x).reshape(B, K, 3)
        z_rej = self.b_rej.expand(B) if self.with_static_rej else None
        return logits_3state, z_rej

    @torch.no_grad()
    def select_and_score(
        self,
        q: torch.Tensor,
        tok: torch.Tensor,
        geom: torch.Tensor,
        mode: str = "list_margin",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Variant A ('log_odds') or Variant B ('list_margin') inference readout."""
        logits_3state, z_rej = self.forward(q, tok, geom)
        if mode == "log_odds":
            sc_mat = logits_3state[..., 0] - torch.logsumexp(logits_3state[..., 1:], dim=-1)
            k_hat = sc_mat.argmax(dim=1)
            s_acc = sc_mat.gather(1, k_hat[:, None])[:, 0]
        elif mode == "list_margin":
            if z_rej is None:
                raise ValueError("Variant B readout requires with_static_rej=True.")
            z_read = logits_3state[..., 0]
            k_hat = z_read.argmax(dim=1)
            s_acc = z_read.gather(1, k_hat[:, None])[:, 0] - z_rej
        else:
            raise ValueError(f"Unknown readout mode: {mode}")
        return k_hat, s_acc
