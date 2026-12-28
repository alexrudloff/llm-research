"""Unit tests for EXP-032 HOPE 2nd-order cooperative pruning and verified teacher-trace filtering."""

from __future__ import annotations

import numpy as np

from jepa_lm.exp032_hope_gemq_ops import (
    compute_pair_energy_retention,
    filter_verified_teacher_traces,
    select_hope_cooperative_experts,
)


def test_hope_2nd_order_preserves_cooperative_cluster_over_isolated_experts() -> None:
    """When two experts strongly co-activate with seed experts, HOPE must prefer them over isolated medium experts."""
    n_layers, n_exp = 2, 16
    s1 = np.zeros((n_layers, n_exp), dtype=np.float32)
    c2 = np.zeros((n_layers, n_exp, n_exp), dtype=np.float32)

    for li in range(n_layers):
        # Seed experts 0, 1 have highest 1st-order REAP
        s1[li, 0] = 10.0
        s1[li, 1] = 9.0
        # Isolated experts 2, 3 have slightly higher 1st-order REAP than cooperative experts 4, 5
        s1[li, 2] = 4.2
        s1[li, 3] = 4.1
        s1[li, 4] = 3.8
        s1[li, 5] = 3.7
        # Massive pairwise co-activation synergy between {0, 1} and {4, 5}!
        for a in (0, 1):
            for b in (4, 5):
                c2[li, a, b] = 50.0
                c2[li, b, a] = 50.0
        c2[li, 4, 5] = 40.0
        c2[li, 5, 4] = 40.0

    # Pure REAP (alpha=0.0) selects [0, 1, 2, 3]
    reap_kept = select_hope_cooperative_experts(s1, c2, k_keep=4, alpha=0.0, seed_top=2)
    assert set(reap_kept[0].tolist()) == {0, 1, 2, 3}

    # HOPE 2nd-order (alpha=0.6) selects [0, 1, 4, 5] and retains vastly more pair energy!
    hope_kept = select_hope_cooperative_experts(s1, c2, k_keep=4, alpha=0.6, seed_top=2)
    assert set(hope_kept[0].tolist()) == {0, 1, 4, 5}

    r_reap = compute_pair_energy_retention(s1, c2, reap_kept)
    r_hope = compute_pair_energy_retention(s1, c2, hope_kept)
    assert r_hope["mean_2nd_order_pair_retention"] > 0.99
    assert r_reap["mean_2nd_order_pair_retention"] < 0.05


def test_filter_verified_teacher_traces_rejects_wrong_and_leaked() -> None:
    cands = [
        {"problem": "What is 6 * 7?", "gold": "42", "teacher_solution": "Let us compute 6 times 7 carefully. 6 * 7 = 42, so the final answer is \\boxed{42}." + " " * 30},
        {"problem": "What is 8 * 9?", "gold": "72", "teacher_solution": "Computing 8 * 9 gives 71, so the final answer is \\boxed{71}." + " " * 40},
        {"problem": "Leaked test question?", "gold": "5", "teacher_solution": "Obviously the answer is five, which we write as \\boxed{5} after checking every step." + " " * 30},
    ]
    verified, stats = filter_verified_teacher_traces(cands, heldout_test_questions=["leaked test question?"])
    assert len(verified) == 1
    assert verified[0]["gold"] == "42"
    assert stats["filtered_leaked"] == 1
    assert stats["exact_correct"] == 1
