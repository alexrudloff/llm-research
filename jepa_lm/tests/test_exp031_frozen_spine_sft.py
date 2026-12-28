"""Unit tests for EXP-031 frozen-spine partitioning, disjoint splits, Lean proof scorer, and selectivity math."""

from __future__ import annotations

import numpy as np

from jepa_lm.exp031_expert_sft_ops import (
    compute_forgetting_and_selectivity,
    extract_lean_proof_body,
    partition_spine_and_delta_experts,
    score_lean_proof_generation,
    select_append_init_experts,
    split_riemann8k_disjoint,
    verify_math_train_disjoint,
)


def test_partition_spine_and_delta_is_disjoint_and_protects_outlier() -> None:
    rng = np.random.default_rng(11)
    u = rng.uniform(0.0, 1.0, size=(48, 128)).astype(np.float32)
    d = rng.uniform(0.0, 1.0, size=(48, 128)).astype(np.float32)
    # Inject massive-activation outlier at L02 expert 77
    u[2, 77] = 999.0
    d[2, 77] = 500.0

    spine, delta = partition_spine_and_delta_experts(u, d, k_total=48, k_spine=16)
    assert len(spine) == 48 and len(delta) == 48
    for li in range(48):
        assert len(spine[li]) == 16 and len(delta[li]) == 32
        assert set(spine[li].tolist()).isdisjoint(set(delta[li].tolist()))
    # Outlier expert 77 MUST be locked in frozen spine[2] (rank 0) and excluded from trainable delta[2]!
    assert int(spine[2][0]) == 77
    assert 77 not in set(delta[2].tolist())


def test_select_append_init_experts_shape() -> None:
    rng = np.random.default_rng(3)
    t = rng.uniform(0.0, 1.0, size=(48, 128))
    t[0, 5] = 100.0
    app = select_append_init_experts(t, k_append=8)
    assert len(app) == 48
    assert app[0].shape == (8,)
    assert int(app[0][0]) == 5


def test_disjoint_riemann8k_and_math_splits() -> None:
    rows = [{"id": f"thm_{i}", "user": f"theorem t{i} : True := by ?PROOF", "proof": "by trivial"} for i in range(100)]
    tr, te = split_riemann8k_disjoint(rows, n_train=70, n_test=30, seed=31)
    assert len(tr) == 70 and len(te) == 30
    assert {r["id"] for r in tr}.isdisjoint({r["id"] for r in te})

    math_tr = [{"problem": "Compute 2 + 2.", "solution": "4"}, {"problem": "Compute 3 + 5.", "solution": "8"}]
    math_te = [{"question": "  compute   2 + 2. "}]
    clean = verify_math_train_disjoint(math_tr, math_te)
    assert len(clean) == 1 and clean[0]["problem"] == "Compute 3 + 5."


def test_lean_proof_extractor_and_scorer() -> None:
    raw = '<think>Let us prove by intro and ring.</think>\n{"proof": "by\\n  intro x\\n  ring"}'
    extracted = extract_lean_proof_body(raw)
    assert extracted == "by\n  intro x\n  ring"

    gold = "by\n  intro x\n  ring"
    perfect = score_lean_proof_generation(raw, gold)
    assert perfect["valid_structure"] == 1.0
    assert perfect["no_sorry"] == 1.0
    assert perfect["tactic_f1"] == 1.0
    assert perfect["rouge_l_f1"] == 1.0

    cheating = score_lean_proof_generation("```lean\nby\n  sorry\n```", gold)
    assert cheating["no_sorry"] == 0.0
    assert cheating["valid_structure"] == 0.0


def test_forgetting_and_selectivity_math() -> None:
    base = {"code_40_pass1": 0.925, "gsm8k_acc": 0.95, "facts_120_acc": 0.875, "prose_ppl": 72.4}
    cur = {"code_40_pass1": 0.925, "gsm8k_acc": 0.95, "facts_120_acc": 0.85, "prose_ppl": 73.1}
    out = compute_forgetting_and_selectivity(
        base, cur, {"target_append_rate": 0.48, "offdomain_append_rate": 0.02}
    )
    assert out["delta_code_40_pass1"] == 0.0
    assert out["delta_facts_120_acc"] == -0.025
    assert out["routing_selectivity_ratio"] == 24.0
