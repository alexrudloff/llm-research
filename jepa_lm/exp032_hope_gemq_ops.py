"""EXP-032: Pure-NumPy HOPE 2nd-Order Co-Activation Pruning, Teacher Rejection-Sampling & Distillation Utils.

Zero MLX/PyTorch dependency so every algorithm is unit-testable in any Python environment:
  1. `select_hope_cooperative_experts`: Implements a 2nd-order HOPE-inspired greedy cooperative expert
     selector combining 1st-order REAP marginal energy `S[l, i]` with 2nd-order pairwise co-activation
     synergy `C[l, i, j]` (preserving cooperative expert pairs that co-activate on the same tokens!).
  2. `compute_pair_energy_retention`: Measures exact fraction of 1st-order and 2nd-order co-activation
     energy retained by any kept subset `K` vs full `E` experts.
  3. `filter_verified_teacher_traces`: Filters teacher-generated CoT solutions strictly by exact
     mathematical answer verification (`answers_match`), deduplicating and verifying disjointness from test.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from jepa_lm.exp024_benchmarks import answers_match, extract_final_answer


def _norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def select_hope_cooperative_experts(
    reap_1st: np.ndarray,
    coact_2nd: np.ndarray,
    k_keep: int,
    *,
    alpha: float = 0.5,
    seed_top: int = 8,
) -> np.ndarray:
    """HOPE-inspired 2nd-order cooperative expert selection maximizing joint retained pair energy.

    Args:
        reap_1st: `(L, E)` 1st-order REAP saliency `sum_t g_{t,i} * ||f_i(x_t)||`.
        coact_2nd: `(L, E, E)` symmetric 2nd-order co-activation synergy matrix
            `sum_t (g_{t,i} ||f_i||) * (g_{t,j} ||f_j||)` with zero diagonal.
        k_keep: number of experts to retain per layer.
        alpha: weight on 2nd-order cooperative synergy vs 1st-order REAP (`0.0` == pure REAP).
        seed_top: number of top 1st-order experts seeded first (always protects massive-activation outliers!).

    Returns:
        `(L, k_keep)` int32 matrix of kept expert IDs per layer (ordered by selection priority).
    """
    s1 = np.asarray(reap_1st, dtype=np.float64)
    c2 = np.asarray(coact_2nd, dtype=np.float64)
    if s1.ndim != 2 or c2.ndim != 3 or c2.shape != (s1.shape[0], s1.shape[1], s1.shape[1]):
        raise ValueError(f"Shape mismatch: reap_1st={s1.shape}, coact_2nd={c2.shape}")
    n_layers, n_exp = s1.shape
    if not (1 <= k_keep <= n_exp):
        raise ValueError(f"Invalid k_keep={k_keep} for n_exp={n_exp}")

    out = np.zeros((n_layers, k_keep), dtype=np.int32)
    seed_k = min(max(1, int(seed_top)), k_keep)

    for li in range(n_layers):
        row1 = np.maximum(s1[li], 0.0)
        mat2 = np.maximum(c2[li], 0.0).copy()
        np.fill_diagonal(mat2, 0.0)
        # Symmetrize cleanly
        mat2 = 0.5 * (mat2 + mat2.T)

        # Normalize 1st-order and 2nd-order scales per layer so `alpha` is strictly scale-invariant!
        norm1 = row1 / max(float(row1.max()), 1e-12)
        pair_row_sums = mat2.sum(axis=1)
        norm2_scale = max(float(pair_row_sums.max()), 1e-12)
        mat2_norm = mat2 / norm2_scale

        # Seed with top `seed_k` 1st-order REAP experts (protects L01-L03/L47 outlier & universal experts)
        init_order = np.argsort(-row1, kind="mergesort")[:seed_k].tolist()
        selected: list[int] = list(init_order)
        in_sel = np.zeros((n_exp,), dtype=bool)
        in_sel[selected] = True

        # Maintain incremental cooperative synergy `coop[j] = sum_{i in selected} mat2_norm[i, j]`
        coop = mat2_norm[selected].sum(axis=0)

        while len(selected) < k_keep:
            # Objective: `(1 - alpha) * marginal_1st[j] + alpha * marginal_2nd_coop_with_selected[j]`
            # Scale `coop` by `(k_keep / max(len(selected), 1))`? No — normalize `coop` over remaining candidates
            # so 2nd-order signal stays balanced throughout selection!
            rem_mask = ~in_sel
            coop_rem_max = max(float(coop[rem_mask].max()), 1e-12)
            norm1_rem_max = max(float(norm1[rem_mask].max()), 1e-12)
            score = (1.0 - alpha) * (norm1 / norm1_rem_max) + alpha * (coop / coop_rem_max)
            score[in_sel] = -1e18
            best = int(np.argmax(score))
            selected.append(best)
            in_sel[best] = True
            coop = coop + mat2_norm[best]

        out[li] = np.array(selected, dtype=np.int32)
    return out


def compute_pair_energy_retention(
    reap_1st: np.ndarray,
    coact_2nd: np.ndarray,
    kept_idx: np.ndarray,
) -> dict[str, float]:
    """Compute exact mean 1st-order REAP retention and 2nd-order pairwise co-activation energy retention."""
    s1 = np.maximum(np.asarray(reap_1st, dtype=np.float64), 0.0)
    c2 = np.maximum(np.asarray(coact_2nd, dtype=np.float64), 0.0)
    n_layers = s1.shape[0]
    r1_list, r2_list = [], []
    for li in range(n_layers):
        k = kept_idx[li]
        tot1 = max(float(s1[li].sum()), 1e-12)
        r1_list.append(float(s1[li, k].sum()) / tot1)
        m2 = c2[li].copy()
        np.fill_diagonal(m2, 0.0)
        tot2 = max(float(m2.sum()), 1e-12)
        sub2 = m2[np.ix_(k, k)]
        r2_list.append(float(sub2.sum()) / tot2)
    return {
        "mean_1st_order_retention": round(float(np.mean(r1_list)), 4),
        "mean_2nd_order_pair_retention": round(float(np.mean(r2_list)), 4),
    }


def filter_verified_teacher_traces(
    candidates: list[dict[str, str]],
    heldout_test_questions: list[str],
    *,
    min_chars: int = 80,
    max_chars: int = 3200,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Keep ONLY teacher CoT solutions that (a) match exact gold answer, (b) are non-degenerate, and (c) are disjoint from test."""
    test_norm = {_norm_q(q) for q in heldout_test_questions}
    verified: list[dict[str, str]] = []
    seen_q: set[str] = set()
    n_correct = 0
    n_leaked = 0

    for row in candidates:
        q = str(row.get("problem", row.get("question", "")))
        gold = str(row.get("gold", ""))
        pred_txt = str(row.get("teacher_solution", ""))
        nq = _norm_q(q)
        if not q or not gold or not pred_txt:
            continue
        if nq in test_norm:
            n_leaked += 1
            continue
        if nq in seen_q:
            continue
        if answers_match(extract_final_answer(pred_txt), gold):
            n_correct += 1
            if min_chars <= len(pred_txt) <= max_chars:
                seen_q.add(nq)
                verified.append({"problem": q, "solution": pred_txt, "gold": gold, "level": str(row.get("level", ""))})

    stats = {
        "total_candidates": len(candidates),
        "exact_correct": n_correct,
        "pass_rate": round(n_correct / max(len(candidates), 1), 4),
        "filtered_leaked": n_leaked,
        "kept_verified_traces": len(verified),
    }
    return verified, stats
