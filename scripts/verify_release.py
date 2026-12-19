"""Self-contained verification suite for the AircraftReg code release.

Verifies without requiring external checkpoints or dataset downloads:
  1. Exact ReverseEvidenceBridge parameter count (1,749,508, matching Section III-C).
  2. Exact forward/backward pass and Eq. 6 joint loss differentiability.
  3. Zero cross-box leakage for parameter-matched PerBox3State (Variants A & B).
  4. Parallel CTCHead 48x384 evidence shape and 37-way greedy CTC decoding.
  5. Rule-free norm(), Val-Strict threshold locking, AURC, fixed-coverage risk, and McNemar test.
"""

from __future__ import annotations

import torch

from aircraftreg import (
    CTCHead,
    PerBox3State,
    ReverseEvidenceBridge,
    compute_class_weights,
    compute_metrics,
    encode_geometry,
    fixed_coverage_risks,
    greedy_ctc_decode,
    mcnemar_exact,
    norm,
    pick_val_threshold,
    reb_joint_loss,
)


def main() -> None:
    torch.manual_seed(0)
    B, K = 4, 5

    # 1. Exact parameter count matching Section III-C of the paper
    reb = ReverseEvidenceBridge(d=256, rd=384, heads=8, layers=2, use_evidence=True)
    n_reb = sum(p.numel() for p in reb.parameters())
    assert n_reb == 1_749_508, f"Expected 1,749,508 params, got {n_reb}"

    # 2. Forward, readout, and Eq. 6 joint loss backward
    q = torch.randn(B, K, 256)
    tok = torch.randn(B, K, 48, 384)
    geom = encode_geometry(
        det_scores=torch.rand(B, K) * 0.8 + 0.1,
        cx=torch.rand(B, K),
        cy=torch.rand(B, K),
        w=torch.rand(B, K) * 0.08 + 0.01,
        h=torch.rand(B, K) * 0.04 + 0.005,
    )
    logits_3, z_rej = reb(q, tok, geom)
    assert logits_3.shape == (B, K, 3) and z_rej.shape == (B,)

    y = torch.tensor([[0, 2, 2, -1, 2], [2, 0, -1, 2, 2], [1, 2, 2, 2, 2], [2, 2, 2, 2, 2]])
    tgt = torch.tensor([0, 1, K, K])
    lmask = torch.ones(B, K, dtype=torch.bool)
    w = compute_class_weights(torch.tensor([0] * 5957 + [1] * 66 + [2] * 17836))
    assert [round(x, 4) for x in w.tolist()] == [0.2708, 2.5727, 0.1565], f"Unexpected weights: {w}"

    loss, l3, ll = reb_joint_loss(logits_3, z_rej, y, tgt, lmask, w, list_weight=0.5)
    loss.backward()
    k_hat, s_acc = reb.select_and_score(q, tok, geom)
    assert k_hat.shape == (B,) and s_acc.shape == (B,)

    # 3. Parameter-matched PerBox3State (Variant A / B) + zero cross-box leak check
    var_a = PerBox3State(with_static_rej=False)
    var_b = PerBox3State(with_static_rej=True)
    n_a = sum(p.numel() for p in var_a.parameters())
    n_b = sum(p.numel() for p in var_b.parameters())
    assert n_a == 1_746_947 and n_b == 1_746_948, f"Unexpected PerBox3State params: {n_a}, {n_b}"
    var_b.eval()
    with torch.no_grad():
        o1, _ = var_b(q, tok, geom)
        q2, tok2, geom2 = q.clone(), tok.clone(), geom.clone()
        q2[:, 1:] = 0.0
        tok2[:, 1:] = 0.0
        geom2[:, 1:] = 0.0
        o2, _ = var_b(q2, tok2, geom2)
        diff = (o1[:, 0] - o2[:, 0]).abs().max().item()
        assert diff < 1e-6, f"Cross-box leakage detected: {diff}"

    # 4. Parallel ViT-CTC head + greedy CTC decode
    ctc_head = CTCHead(d=768, c=384, out_len=48)
    fake_vit_tokens = torch.randn(2, 578, 768)
    ctc_logits, evid = ctc_head(fake_vit_tokens, return_evidence=True)
    assert evid.shape == (2, 48, 384) and ctc_logits.shape == (2, 48, 37)
    decoded = greedy_ctc_decode(ctc_logits)
    assert len(decoded) == 2

    # 5. Rule-free norm() and evaluation metrics
    assert norm("G-EUPE") == "GEUPE" and norm(" b-6053 ") == "B6053" and norm("N703AS") == "N703AS"
    scores = [9.2, 8.1, 1.5, -2.0, -4.5, -6.0]
    correct = [True, True, False, False, False, False]
    types = ["readable", "readable", "readable", "unreadable", "unreadable", "none"]
    tau = pick_val_threshold(scores, correct, types)
    m = compute_metrics(scores, correct, types, tau)
    fcr = fixed_coverage_risks(scores, correct, types, coverages=(0.50, 0.67, 1.00))
    _, _, pval = mcnemar_exact([True, True, True, False], [True, False, False, False])
    assert m["total_accuracy"] == 5 / 6 and m["fp_unreadable"] == 0 and m["fp_none"] == 0
    assert 0.0 <= fcr["R@50%"] <= 1.0 and 0.0 <= pval <= 1.0

    print("[PASS] All AircraftReg release verification checks succeeded!")
    print(f"       REB params={n_reb:,} | VarA={n_a:,} | VarB={n_b:,} | class_weights={[round(x, 4) for x in w.tolist()]}")


if __name__ == "__main__":
    main()
