"""Quality-aware three-state label assignment and joint three-state + list rejection loss (Eq. 6)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .norm import box_iou, norm


def compute_class_weights(labels: torch.Tensor) -> torch.Tensor:
    """Square-root inverse-frequency weights normalized to unit mean (Section III-C).

    For the Train-Strict + Distill-Pool proposal counts [5957, 66, 17836],
    this yields [0.2708, 2.5727, 0.1565].
    """
    freq = torch.tensor([(labels == c).sum().item() for c in range(3)], dtype=torch.float32)
    w = (freq.sum() / freq.clamp(min=1.0)).sqrt()
    return w / w.mean()


def assign_quality_aware_labels(
    item: Dict[str, Any],
    boxes: Sequence[Sequence[float]],
    det_scores: Sequence[float],
    reads: Sequence[str],
) -> Tuple[List[int], int, List[bool]]:
    """Assign quality-aware 3-state candidate labels and (K+1)-way list rejection targets.

    Args:
        item: Dict containing keys ``type`` in {'readable', 'unreadable', 'none', 'distill'},
              ``refs`` (list of (box, normalized_text) tuples), and optional ``identity``.
        boxes: Top-K candidate boxes [x1, y1, x2, y2].
        det_scores: Top-K detector confidences.
        reads: Top-K normalized ViT-CTC transcriptions.

    Returns:
        y: Length-K candidate labels (0=readable, 1=visible-unreadable, 2=not-registration, -1=ignore).
        target: List target index in {0..K-1}, K for [REJ], or -1 to ignore image in L_list.
        lmask: Length-K boolean mask excluding duplicate valid positives from the softmax denominator.
    """
    K = len(boxes)
    y = [-1] * K
    typ = item["type"]
    refs = item.get("refs", [])
    gts = [b for b, _ in refs]
    best_iou = [max((box_iou(b, g) for g in gts), default=0.0) for b in boxes]
    ident = norm(item.get("identity", ""))
    own = [bool(ident) and (norm(r) == ident) for r in reads]

    if typ == "distill":
        ok = [k for k in range(K) if norm(reads[k]) == ident]
        if not ok:
            return y, -1, [True] * K
        anchor = max(ok, key=lambda k: det_scores[k])
        for k in range(K):
            ov = box_iou(boxes[k], boxes[anchor])
            if k in ok and ov >= 0.7:
                y[k] = 0
            elif ov < 0.3 and not own[k]:
                y[k] = 2
        target = anchor
    elif typ == "readable":
        text = (
            {k: norm(max(refs, key=lambda r: box_iou(boxes[k], r[0]))[1]) for k in range(K)}
            if gts
            else {}
        )
        ok = [k for k in range(K) if best_iou[k] >= 0.5 and norm(reads[k]) == text[k]]
        best = max(ok, key=lambda k: best_iou[k]) if ok else None
        for k in range(K):
            if best is not None and k in ok and box_iou(boxes[k], boxes[best]) >= 0.7:
                y[k] = 0
            elif best_iou[k] < 0.3 and not own[k]:
                y[k] = 2
        target = best if best is not None else -1
    elif typ == "unreadable":
        for k in range(K):
            if best_iou[k] >= 0.7:
                y[k] = 1
            elif best_iou[k] < 0.3 and not own[k]:
                y[k] = 2
        target = K
    else:  # 'none': no visible registration
        for k in range(K):
            y[k] = 2
        target = K

    # Mask duplicate positive boxes out of L_list softmax denominator to avoid self-competition.
    lmask = [not (y[k] == 0 and k != target) for k in range(K)]
    return y, target, lmask


def reb_joint_loss(
    logits_3state: torch.Tensor,
    z_rej: Optional[torch.Tensor],
    y: torch.Tensor,
    target: torch.Tensor,
    lmask: torch.Tensor,
    class_weights: torch.Tensor,
    list_weight: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute joint objective L = L_3-state + 0.5 * L_list (Eq. 6).

    Args:
        logits_3state: [B, K, 3] candidate three-state logits.
        z_rej: [B] rejection logit (or None for Variant A with list_weight=0).
        y: [B, K] candidate labels in {-1, 0, 1, 2}.
        target: [B] image-level list targets in {-1, 0..K}.
        lmask: [B, K] boolean mask for list softmax denominator.
        class_weights: [3] square-root inverse-frequency weights.
        list_weight: Scalar multiplier on L_list (default 0.5).

    Returns:
        (total_loss, loss_3state, loss_list).
    """
    valid_c = y >= 0
    loss_3state = (
        F.cross_entropy(logits_3state[valid_c], y[valid_c], weight=class_weights.to(logits_3state.device))
        if valid_c.any()
        else logits_3state.sum() * 0.0
    )

    if list_weight > 0.0 and z_rej is not None:
        list_logits = torch.cat(
            [logits_3state[..., 0].masked_fill(~lmask, -1e4), z_rej[:, None]], dim=1
        )
        valid_img = target >= 0
        loss_list = (
            F.cross_entropy(list_logits[valid_img], target[valid_img])
            if valid_img.any()
            else list_logits.sum() * 0.0
        )
    else:
        loss_list = logits_3state.sum() * 0.0

    total_loss = loss_3state + list_weight * loss_list
    return total_loss, loss_3state, loss_list
