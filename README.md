# AircraftReg: From Reading to Deciding — A Three-State Benchmark and Reverse Evidence Bridging for Visual Aircraft Registration Identification

[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-4A78A0.svg)](LICENSE)
[![Data Policy: Manifest Only](https://img.shields.io/badge/Data%20Policy-URL%20Manifests%20Only-4F8A70.svg)](DATA_LICENSE.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-C87A5F.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-4A78A0.svg)](https://pytorch.org/)

Official repository for **"From Reading to Deciding: A Three-State Benchmark and Reverse Evidence Bridging for Visual Aircraft Registration Identification"** *(under review)*.

<p align="center">
  <img src="assets/fig1_motivation.png" width="96%" alt="AircraftReg Motivation and Three-State Challenges"/>
</p>

## Highlights

- **AircraftReg Three-State Benchmark:** Curated from **107,474** multi-source aviation photographs spanning **578 airports** and **81 ICAO nationality prefixes** into strictly metadata-isolated partitions (**8,492** annotated images, **2,140** disjoint aircraft IDs, **10,780** bounding-box instances: 4,179 human + 6,601 self-distilled weak boxes) with explicit three-state labels (*readable*, *visible-but-unreadable*, *no-number*) and transparent checksum / perceptual-hash ($\text{ED}=0$) collision auditing.
- **Reverse Evidence Bridging (REB):** A lightweight **1.75M-parameter** (`1,749,508`) decision head over frozen RT-DETRv2-R18 and language-prior-free Parallel ViT-CTC backbones. REB routes pre-CTC sequence features ($48 \times 384$) *backward* ($\mathrm{Rec} \to \mathrm{Det}$) into top-$K$ ($K=5$) detector queries via Evidence Cross-Attention (ECA), coupled with a learnable `[REJ]` token through List-Wise Self-Attention (LSA) and class-weighted three-state + list rejection supervision—**with zero country-specific regex rules**.
- **Verified Two-Regime Deployment Behavior:** Recovers **76.53%** of the top-5 joint ranking gap (**84.45%** forced accuracy, **81.31%** total accuracy, **0.9409** AUROC, **0.0927** AURC at **123.1 ms/img**), significantly lowering selective risk in 60%–70% high-precision triage regimes over parameter-matched per-box Variant B while holding up under strict **100% Human-Only (zero-distillation)** supervision.

---

## Release Roadmap

- [x] Core **Reverse Evidence Bridging (`ReverseEvidenceBridge`)** and parameter-matched per-box controls (`PerBox3State` Variants A & B)
- [x] Language-prior-free **Parallel ViT-CTC Head (`CTCHead`, `ParallelViTCTC`)** and greedy CTC decoder
- [x] Quality-aware **Joint Three-State + List Rejection Loss** (`L = L_3-state + 0.5 * L_list`)
- [x] Unified **Evaluation & Statistical Suite** (`norm()`, Forced/Total Accuracy, AUROC, AURC, Fixed-Coverage Risk `R@c`, exact McNemar test)
- [x] Three-state annotation & prediction JSON schema (`docs/annotation_schema.json`) and self-contained verification test (`scripts/verify_release.py`)
- [ ] Full 107,474-image copyright-compliant URL manifest & split annotations *(to be released upon paper acceptance)*
- [ ] Frozen RT-DETRv2-R18, Parallel ViT-CTC, and REB checkpoints *(to be released via GitHub Releases / Hugging Face upon acceptance)*

---

## Dataset Statistical Profile

<p align="center">
  <img src="assets/fig3_statistics.png" width="96%" alt="AircraftReg Statistical Profile"/>
</p>

| Partition | Supervision | #Images | Readable | Unreadable | No-Number | #IDs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Pool | Metadata | 107,474 | — | — | — | 2,758 |
| **Train-Strict** | Human | 1,600 | 1,434 | 97 | 69 | 291 |
| **Distill-Pool** | Weak (Self-Distilled) | 3,519 | — | — | — | 909 |
| **Val-Strict** | Human | 400 | 358 | 23 | 19 | 73 |
| **Val-Recog** | Human | 392 | 365 | 22 | 5 | 150 |
| **Benchmark (Sealed)** | Human | **2,581** | **2,309** | **136** | **136** | **717** |

> **Copyright-Compliant Distribution Policy:** To respect third-party aviation photographer copyrights across PlanePictures, Wikimedia Commons, FlightAware, and AirPics, this repository **never hosts raw third-party image binaries**. Upon full release, only image-level metadata, source URL manifests, and three-state split annotations will be distributed. See [`DATA_LICENSE.md`](DATA_LICENSE.md) for details.

---

## Method Overview

<p align="center">
  <img src="assets/fig5_architecture.png" width="96%" alt="Reverse Evidence Bridging Architecture"/>
</p>

## Main Benchmark Results ($N = 2,581$, Zero Format Regex)

| Method | Venue | Forced (%) ↑ | Thr. (%) ↑ | Total (%) ↑ | AUROC ↑ | AURC ↓ | FP<sub>None</sub> (/136) ↓ | FP<sub>Unrd</sub> (/136) ↓ | Latency (ms) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Block I: Localized Box ($\text{IoU}\ge 0.5$) + Exact `norm()` String* | | | | | | | | | |
| DeepSolo-R50 | CVPR'23 | 68.95 | 68.38 | 67.14 | 0.9167 | 0.1863 | 26.0 | 92.0 | 506.1* |
| DG-Bridge | CVPR'24 | 69.42 | 69.29 | 66.33 | 0.7768 | 0.1978 | 65.0 | 95.0 | 920.1* |
| DNTextSpotter-R50 | MM'24 | 77.13 | 76.74 | 74.78 | 0.9302 | 0.1555 | 34.0 | 80.0 | 569.0* |
| PP-OCRv5 | TechRep'25 | 73.67 | 72.98 | 72.10 | 0.8501 | 0.1579 | 22.0 | 74.0 | 123.4 |
| Ours (REB, 100% Human) | Ours | 75.20 | 72.41 | 72.92 ± 0.74 | 0.9118 | 0.1563 | 8.3 | 53.7 | **123.1** |
| **Ours (REB, Full)** | **Ours** | **84.45** | **80.99** | **81.31 ± 1.28** | **0.9409** | **0.0927** | **4.7** | **38.7** | **123.1** |
| *Block II: Box-Free Whole-Image VLM Reference (No Box; Discrete JSON)* | | | | | | | | | |
| Qwen2.5-VL-7B (Zero-Shot) | TechRep'25 | 76.31 | 67.56 | 68.93 | — | — | 6.0 | 47.0 | 3414.1 |
| Qwen2.5-VL-7B (QLoRA) | TechRep'25 | 71.46 | 68.60 | 70.13 | — | — | 3.0 | 43.0 | 3703.6 |

<sub>*Deformable-attention baselines run with pure-PyTorch `grid_sample` on RTX 5070 Ti (`sm_120`, reference latency only).</sub>

---

## Quick Start

### 1. Install Environment

```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Run Self-Contained Verification Suite

Verify exact parameter counts (`1,749,508` for REB Full; `1,746,947` / `1,746,948` for Per-Box Variants A/B), zero cross-box leakage, `48×384` pre-CTC feature shapes, joint loss backward pass, and all evaluation metrics without downloading external weights:

```bash
python scripts/verify_release.py
```

### 3. Train REB on Cached Frozen Features

```bash
python scripts/train_reb.py \
  --cache-dir /path/to/frozen_caches \
  --variant full \
  --seed 0 \
  --out-dir runs/reb_full_s0
```

Supported `--variant` options: `full` (Ours Full), `no_evid` (Ours w/o Evidence), `var_a` (Per-Box Log-Odds), and `var_b` (Per-Box Static `b_rej`). Add `--human-only` for strict 100% Human-Only (zero-distillation) training.

### 4. Unified Benchmark Evaluation

```bash
python scripts/evaluate_predictions.py \
  --gt /path/to/benchmark_gt.json \
  --pred /path/to/predictions.jsonl \
  --threshold 7.40
```

---

## Repository Layout

```text
AircraftReg/
├── aircraftreg/
│   ├── models/
│   │   ├── reb.py              # ReverseEvidenceBridge (1.75M) & PerBox3State (Var. A/B)
│   │   └── vit_ctc.py          # Parallel ViT-CTC head (48x384 pre-CTC features) & greedy CTC
│   ├── losses.py               # Quality-aware 3-state labels + joint L_3-state + 0.5*L_list
│   ├── metrics.py              # Forced/Total Acc, AUROC, AURC, R@c, Val-Strict tau, McNemar
│   └── norm.py                 # Rule-free A-Z/0-9 normalizer, Levenshtein ED, box IoU
├── scripts/
│   ├── verify_release.py       # Self-contained unit test & exact parameter audit
│   ├── train_reb.py            # REB & decoupled ablation training script
│   └── evaluate_predictions.py # Unified rule-free Benchmark evaluator
├── docs/
│   └── annotation_schema.json  # Illustrative three-state annotation & prediction JSON schema
├── assets/                     # Paper figures (Fig. 1, Fig. 3, Fig. 5)
├── LICENSE                     # MIT License (source code)
└── DATA_LICENSE.md             # Copyright-compliant manifest-only data policy
```

## License

- Source code in this repository is released under the [MIT License](LICENSE).
- Benchmark metadata and annotations are governed by the research-only, copyright-compliant manifest policy documented in [`DATA_LICENSE.md`](DATA_LICENSE.md).

## Citation

A formal BibTeX entry will be updated upon publication.
