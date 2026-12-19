"""Standalone training and Val-Strict threshold locking for Reverse Evidence Bridging (REB).

Trains on frozen RT-DETRv2 + Parallel ViT-CTC feature caches (supports Ours Full,
Ours w/o Evidence, Variant A per-box log-odds, and Variant B per-box static b_rej).

Example:
    python scripts/train_reb.py \
        --cache-dir /path/to/frozen_caches \
        --variant full \
        --seed 0 \
        --out-dir runs/reb_full_s0
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from aircraftreg import (
    PerBox3State,
    ReverseEvidenceBridge,
    assign_quality_aware_labels,
    box_iou,
    compute_class_weights,
    compute_metrics,
    norm,
    pick_val_threshold,
    reb_joint_loss,
)


def build_batch_tensors(rows: List[Dict], K: int) -> Tuple[torch.Tensor, ...]:
    q = torch.stack([r["q"][:K].float() for r in rows])
    tok = torch.stack([r["tok"][:K].float() for r in rows])
    geom = torch.stack([r["geom"][:K].float() for r in rows])
    valid = torch.ones(len(rows), K, dtype=torch.bool)
    labs = [
        assign_quality_aware_labels(r["item"], r["boxes"][:K], r["det"][:K], r["reads"][:K])
        for r in rows
    ]
    y = torch.tensor([x[0] for x in labs], dtype=torch.long)
    tgt = torch.tensor([x[1] for x in labs], dtype=torch.long)
    lmask = torch.tensor([x[2] for x in labs], dtype=torch.bool)
    return q, tok, geom, valid, y, tgt, lmask


@torch.no_grad()
def predict_rows(model: torch.nn.Module, rows: List[Dict], K: int, variant: str, device: torch.device):
    model.eval()
    picks, scores = [], []
    for i in range(0, len(rows), 64):
        batch = rows[i : i + 64]
        q = torch.stack([r["q"][:K].float() for r in batch]).to(device)
        tok = torch.stack([r["tok"][:K].float() for r in batch]).to(device)
        geom = torch.stack([r["geom"][:K].float() for r in batch]).to(device)
        if variant in ("full", "no_evid"):
            k_hat, s_acc = model.select_and_score(q, tok, geom)
        elif variant == "var_a":
            k_hat, s_acc = model.select_and_score(q, tok, geom, mode="log_odds")
        else:
            k_hat, s_acc = model.select_and_score(q, tok, geom, mode="list_margin")
        picks.extend(k_hat.cpu().tolist())
        scores.extend(s_acc.cpu().tolist())
    return picks, scores


def score_outcomes(rows: List[Dict], picks: List[int], scores: List[float]):
    correct, types = [], []
    for r, k in zip(rows, picks):
        it = r["item"]
        ok = False
        if it["type"] == "readable" and it.get("refs"):
            gt_box, gt_txt = max(it["refs"], key=lambda rt: box_iou(r["boxes"][k], rt[0]))
            ok = box_iou(r["boxes"][k], gt_box) >= 0.5 and norm(r["reads"][k]) == norm(gt_txt)
        correct.append(ok)
        types.append(it["type"])
    return scores, correct, types


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Reverse Evidence Bridging (REB).")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Directory with cache_btrain.pkl, cache_distill.pkl, cache_bval.pkl")
    parser.add_argument("--variant", choices=["full", "no_evid", "var_a", "var_b"], default="full")
    parser.add_argument("--human-only", action="store_true", help="Train strictly on Train-Strict (zero Distill-Pool)")
    parser.add_argument("--k", type=int, default=5, help="Top-K proposal pool depth (default: 5)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    btrain = pickle.loads((args.cache_dir / "cache_btrain.pkl").read_bytes())
    bval = pickle.loads((args.cache_dir / "cache_bval.pkl").read_bytes())
    distill = [] if args.human_only else pickle.loads((args.cache_dir / "cache_distill.pkl").read_bytes())

    all_y = torch.tensor(
        [
            v
            for r in btrain + distill
            for v in assign_quality_aware_labels(r["item"], r["boxes"][: args.k], r["det"][: args.k], r["reads"][: args.k])[0]
        ],
        dtype=torch.long,
    )
    class_weights = compute_class_weights(all_y)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    if args.variant == "full":
        model = ReverseEvidenceBridge(use_evidence=True).to(device)
        list_w = 0.5
    elif args.variant == "no_evid":
        model = ReverseEvidenceBridge(use_evidence=False).to(device)
        list_w = 0.5
    elif args.variant == "var_a":
        model = PerBox3State(with_static_rej=False).to(device)
        list_w = 0.0
    else:
        model = PerBox3State(with_static_rej=True).to(device)
        list_w = 0.5

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[REB] variant={args.variant} params={n_params:,} class_weights={[round(x, 4) for x in class_weights.tolist()]}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    step_bs = args.batch_size if args.human_only else max(1, args.batch_size // 2)
    total_steps = args.epochs * math.ceil(len(btrain) / step_bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.05)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = btrain[:]
        rng.shuffle(order)
        last_loss = 0.0
        for i in range(0, len(order), step_bs):
            batch_rows = order[i : i + step_bs]
            if not args.human_only:
                batch_rows = batch_rows + rng.sample(distill, min(step_bs, len(distill)))
            q, tok, geom, valid, y, tgt, lmask = build_batch_tensors(batch_rows, args.k)
            logits_3, z_rej = model(q.to(device), tok.to(device), geom.to(device), valid.to(device))
            loss, _, _ = reb_joint_loss(
                logits_3, z_rej, y.to(device), tgt.to(device), lmask.to(device), class_weights, list_weight=list_w
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_loss = float(loss.item())

        if epoch % 5 == 0 or epoch == args.epochs:
            picks, scores = predict_rows(model, bval, args.k, args.variant, device)
            s_val, c_val, t_val = score_outcomes(bval, picks, scores)
            tau_val = pick_val_threshold(s_val, c_val, t_val)
            m_val = compute_metrics(s_val, c_val, t_val, tau_val)
            print(
                f"Epoch {epoch:02d} | loss={last_loss:.4f} | Val-Strict "
                f"Fcd={m_val['forced_accuracy']*100:.2f}% Tot={m_val['total_accuracy']*100:.2f}% "
                f"AUROC={m_val['auroc_rest']:.4f} AURC={m_val['aurc']:.4f} tau={tau_val:.3f}"
            )

    picks, scores = predict_rows(model, bval, args.k, args.variant, device)
    s_val, c_val, t_val = score_outcomes(bval, picks, scores)
    tau_val = pick_val_threshold(s_val, c_val, t_val)
    torch.save(model.state_dict(), args.out_dir / "checkpoint.pt")
    (args.out_dir / "val_summary.json").write_text(
        json.dumps(compute_metrics(s_val, c_val, t_val, tau_val), indent=2), encoding="utf-8"
    )
    print(f"[DONE] Saved checkpoint and Val-Strict locked threshold (tau={tau_val:.4f}) to {args.out_dir}")


if __name__ == "__main__":
    main()
