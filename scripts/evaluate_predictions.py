"""Standalone unified Benchmark evaluator for AircraftReg predictions.

Evaluates any localized (box + string + acceptance score) or box-free prediction JSONL
under the exact paper protocol (zero country-specific format regex).

Example:
    python scripts/evaluate_predictions.py \
        --gt docs/annotation_schema.json \
        --pred predictions.jsonl \
        --threshold 7.40
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aircraftreg import (
    box_iou,
    compute_metrics,
    fixed_coverage_risks,
    norm,
    pick_val_threshold,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate predictions under AircraftReg three-state protocol.")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth split JSON (list of image records)")
    parser.add_argument("--pred", type=Path, required=True, help="Prediction JSONL (one JSON per image id)")
    parser.add_argument("--threshold", type=float, default=None, help="Locked Val-Strict threshold (if omitted, fits on GT)")
    parser.add_argument("--box-free", action="store_true", help="Evaluate string-only accuracy (Block II VLMs)")
    args = parser.parse_args()

    gt_raw = json.loads(args.gt.read_text(encoding="utf-8"))
    gt_items = gt_raw["items"] if isinstance(gt_raw, dict) and "items" in gt_raw else gt_raw
    preds = {
        row["id"]: row
        for line in args.pred.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
    }

    scores, correct, types = [], [], []
    for it in gt_items:
        pr = preds.get(it["id"])
        typ = it["type"]
        types.append(typ)
        if pr is None or pr.get("score") is None:
            scores.append(float("-inf"))
            correct.append(False)
            continue

        sc = float(pr["score"])
        scores.append(sc)
        if typ != "readable" or not it.get("refs"):
            correct.append(False)
            continue

        pred_txt = norm(pr.get("text", ""))
        if args.box_free:
            ok = any(pred_txt == norm(txt) for _, txt in it["refs"])
        else:
            pbox = pr.get("box")
            if pbox is None:
                ok = False
            else:
                gt_box, gt_txt = max(it["refs"], key=lambda rt: box_iou(pbox, rt[0]))
                ok = box_iou(pbox, gt_box) >= 0.5 and pred_txt == norm(gt_txt)
        correct.append(ok)

    thr = args.threshold if args.threshold is not None else pick_val_threshold(scores, correct, types)
    report = compute_metrics(scores, correct, types, thr)
    report["fixed_coverage_risk"] = fixed_coverage_risks(scores, correct, types)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
