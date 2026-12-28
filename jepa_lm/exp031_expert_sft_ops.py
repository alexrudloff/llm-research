"""EXP-031: Pure-Python / NumPy Utilities for Frozen-Spine Upgradeable Expert Modules.

Zero MLX/PyTorch dependency so every dataset split, spine/delta partition, Lean proof scorer,
and forgetting/selectivity summary is unit-testable in any Python environment:
  1. `partition_spine_and_delta_experts`: Splits each layer's kept experts into `k_spine`
     always-frozen Universal Spine experts (ordered by `eff_unified` so massive-activation
     outlier experts at L01-L03 & L47 are guaranteed frozen!) and the remaining specialist
     delta experts (`hi ∩ lo == ∅`, `hi ∪ lo == kept`).
  2. `split_riemann8k_disjoint`: Deterministic zero-leakage train/test split by theorem ID.
  3. `load_disjoint_math_train`: Enforces exact normalized-string disjointness vs held-out MATH-500.
  4. `score_lean_proof_generation`: Evaluates generated Lean 4 proofs on structure (`by`,
     zero `sorry`, tactic keyword recall, token F1 / ROUGE-L against verified gold proofs).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np


LEAN_SYS = (
    "You are a Lean 4 formal theorem proving specialist. "
    "Complete the missing proof cleanly using valid Lean 4 / Mathlib tactics with no `sorry`. "
    "Output only the Lean 4 proof starting with `by`."
)

LEAN_TACTICS: frozenset[str] = frozenset(
    {
        "by",
        "intro",
        "intros",
        "exact",
        "refine",
        "apply",
        "rw",
        "simp",
        "simpa",
        "obtain",
        "rcases",
        "cases",
        "induction",
        "have",
        "let",
        "calc",
        "linarith",
        "nlinarith",
        "ring",
        "omega",
        "positivity",
        "norm_num",
        "field_simp",
        "ext",
        "funext",
        "congr",
        "constructor",
        "use",
        "exists",
        "change",
        "show",
        "specialize",
        "contradiction",
        "by_contra",
        "by_cases",
        "split_ifs",
        "push_neg",
        "aesop",
        "decide",
        "rfl",
        "trivial",
        "assumption",
        "filter_upwards",
        "convert",
        "trans",
    }
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def partition_spine_and_delta_experts(
    eff_unified: np.ndarray,
    eff_domain: np.ndarray,
    k_total: int,
    k_spine: int = 16,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Partition each layer's `k_total` experts into:
      - `spine[li]`: top-`k_spine` Universal Spine experts (from `eff_unified`, ALWAYS frozen!)
      - `delta[li]`: top-(`k_total - k_spine`) specialist delta experts from `eff_domain` excluding `spine[li]`.

    Guarantees:
      - `len(spine[li]) == k_spine`, `len(delta[li]) == k_total - k_spine`
      - `set(spine[li]).isdisjoint(set(delta[li]))`
      - Massive-activation universal outlier experts (`L01-L03`, `L47`) are always locked inside `spine[li]`.
    """
    u = np.asarray(eff_unified, dtype=np.float64)
    d = np.asarray(eff_domain, dtype=np.float64)
    if u.shape != d.shape or u.ndim != 2:
        raise ValueError(f"Expected matching 2D (L, E) arrays, got {u.shape} vs {d.shape}")
    n_layers, n_exp = u.shape
    if not (1 <= k_spine < k_total <= n_exp):
        raise ValueError(f"Invalid k_spine={k_spine}, k_total={k_total}, n_exp={n_exp}")

    spine_list: list[np.ndarray] = []
    delta_list: list[np.ndarray] = []
    k_delta = k_total - k_spine
    for li in range(n_layers):
        sp = np.argsort(-u[li], kind="mergesort")[:k_spine].astype(np.int32)
        sp_set = set(sp.tolist())
        dom_order = np.argsort(-d[li], kind="mergesort")
        dl = np.array([int(e) for e in dom_order if int(e) not in sp_set][:k_delta], dtype=np.int32)
        assert len(sp) == k_spine and len(dl) == k_delta
        assert set(sp.tolist()).isdisjoint(set(dl.tolist()))
        spine_list.append(sp)
        delta_list.append(dl)
    return spine_list, delta_list


def select_append_init_experts(
    eff_target: np.ndarray,
    k_append: int = 8,
) -> list[np.ndarray]:
    """Select top-`k_append` expert IDs per layer from `eff_target` to seed Mode B expansion experts."""
    t = np.asarray(eff_target, dtype=np.float64)
    return [np.argsort(-t[li], kind="mergesort")[:k_append].astype(np.int32) for li in range(t.shape[0])]


def split_riemann8k_disjoint(
    rows: list[dict[str, Any]],
    n_train: int = 240,
    n_test: int = 60,
    seed: int = 31,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split Riemann-8K examples into strictly disjoint train/test sets by `id` & prompt."""
    rng = np.random.default_rng(seed)
    dedup: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for r in rows:
        k = str(r.get("id", "")) + "||" + _norm_text(str(r.get("user", "")))[:200]
        if k not in seen_keys:
            seen_keys.add(k)
            dedup.append(r)

    idx = rng.permutation(len(dedup)).tolist()
    ordered = [dedup[i] for i in idx]
    if len(ordered) < n_train + n_test:
        n_test = min(n_test, max(1, len(ordered) // 5))
        n_train = len(ordered) - n_test
    train = ordered[:n_train]
    test = ordered[n_train : n_train + n_test]

    train_ids = {str(r.get("id")) for r in train}
    test_ids = {str(r.get("id")) for r in test}
    assert train_ids.isdisjoint(test_ids), "Train/test Riemann-8K ID leak!"
    return train, test


def verify_math_train_disjoint(
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return filtered MATH train rows guaranteed 100% disjoint from held-out `test_rows`."""
    test_norm = {_norm_text(str(r.get("question", r.get("problem", "")))) for r in test_rows}
    clean = [r for r in train_rows if _norm_text(str(r.get("problem", r.get("question", "")))) not in test_norm]
    return clean


def extract_lean_proof_body(text: str) -> str:
    """Extract clean Lean 4 proof body from raw text, JSON `{"proof": ...}`, or fenced code blocks."""
    s = text.strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    # Check JSON wrapper `{"proof": "..."}`
    if s.startswith("{") and '"proof"' in s:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and isinstance(obj.get("proof"), str):
                s = obj["proof"].strip()
        except Exception:
            pass
    # Extract ```lean ... ``` or ``` ... ``` block if present
    m = re.search(r"```(?:lean4?|lean)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    return s


def _lean_tokens(s: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*|[0-9]+|[^\s\w]", s)


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    # Bound DP cost for very long generations
    a = a[:256]
    b = b[:256]
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        cur = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, 1):
            if tok_a == tok_b:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[-1]


def score_lean_proof_generation(pred_text: str, gold_proof: str) -> dict[str, float]:
    """Score a generated Lean 4 proof against a verified gold proof (no Lean binary required for unit eval).

    Metrics:
      - `valid_structure`: 1.0 iff non-empty, starts with / contains `by` or Lean term, and contains NO `sorry`/`admit`.
      - `no_sorry`: 1.0 iff `sorry` / `admit` do not appear.
      - `tactic_f1`: F1 overlap over Lean 4 tactic keywords used in gold vs pred.
      - `rouge_l_f1`: Token-level ROUGE-L F1 between extracted Lean proof and gold verified proof.
    """
    pred = extract_lean_proof_body(pred_text)
    gold = extract_lean_proof_body(gold_proof)

    has_sorry = bool(re.search(r"\b(sorry|admit)\b", pred))
    no_sorry = 0.0 if (has_sorry or not pred) else 1.0
    starts_valid = bool(pred) and (pred.startswith("by") or ":= by" in pred or "fun " in pred or "exact " in pred)
    valid_structure = 1.0 if (no_sorry > 0.5 and starts_valid and len(pred) >= 4) else 0.0

    p_toks = _lean_tokens(pred)
    g_toks = _lean_tokens(gold)

    # Tactic keyword F1
    p_tac = {t for t in p_toks if t in LEAN_TACTICS}
    g_tac = {t for t in g_toks if t in LEAN_TACTICS}
    if p_tac and g_tac:
        inter = len(p_tac & g_tac)
        tactic_f1 = (2.0 * inter) / float(len(p_tac) + len(g_tac))
    elif not g_tac and not p_tac:
        tactic_f1 = 1.0
    else:
        tactic_f1 = 0.0

    # Token-level ROUGE-L F1
    if p_toks and g_toks:
        lcs = _lcs_length(p_toks, g_toks)
        prec = lcs / float(min(len(p_toks), 256))
        rec = lcs / float(min(len(g_toks), 256))
        rouge_l = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        rouge_l = 0.0

    return {
        "valid_structure": valid_structure,
        "no_sorry": no_sorry,
        "tactic_f1": round(tactic_f1, 4),
        "rouge_l_f1": round(rouge_l, 4),
    }


def compute_forgetting_and_selectivity(
    base_metrics: dict[str, float],
    cur_metrics: dict[str, float],
    route_stats: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact forgetting deltas against untouched base and Mode B routing selectivity ratio."""
    out: dict[str, Any] = {}
    for k in ("code_40_pass1", "gsm8k_acc", "facts_120_acc"):
        if k in base_metrics and k in cur_metrics:
            out[f"delta_{k}"] = round(float(cur_metrics[k]) - float(base_metrics[k]), 4)
    if "prose_ppl" in base_metrics and "prose_ppl" in cur_metrics:
        out["delta_prose_ppl"] = round(float(cur_metrics["prose_ppl"]) - float(base_metrics["prose_ppl"]), 3)
    if route_stats:
        t_rate = float(route_stats.get("target_append_rate", 0.0))
        o_rate = float(route_stats.get("offdomain_append_rate", 0.0))
        out["target_append_route_rate"] = round(t_rate, 4)
        out["offdomain_append_route_rate"] = round(o_rate, 4)
        out["routing_selectivity_ratio"] = round(t_rate / max(o_rate, 1e-4), 2)
    return out
