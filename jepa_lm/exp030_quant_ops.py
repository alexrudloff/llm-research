"""EXP-030: Pure-NumPy Orthogonal Hadamard Transforms, AdapMoE Non-Uniform Layer Budgets, & Exact Pack Byte Math.

Zero MLX/PyTorch dependency so every mathematical invariant is unit-testable in any Python environment:
  1. Exact orthogonal randomized Walsh-Hadamard matrices:
       - `build_hadamard_matrix(n, seed)` for any power-of-2 dimension (e.g. `D = 2048`).
       - `build_block3_hadamard_matrix(n, seed)` for `3 * 2^k` dimensions (e.g. `I = 768 = 3 * 256`),
         composing an exact `3x3` orthogonal DCT/Helmert matrix with `H_256` and randomized signs so
         outliers anywhere in `0..767` spread uniformly across ALL quantization groups!
  2. `AdapMoE`-inspired Non-Uniform Per-Layer Expert Budget Allocator (`allocate_nonuniform_layer_budgets`):
       - Uses routing frequency distribution (`freq`, immune to massive-activation norm spikes at L01-L03!)
         via a global normalized threshold with exact budget conservation (`sum(k_l) == L * k_avg`) and
         safety bounds `[min_k, max_k]`.
  3. Exact affine-quantized MLX byte accounting (`estimate_qwen3_pack_gb`) for uniform and mixed-precision packs.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _sylvester_hadamard(n: int) -> np.ndarray:
    """Return unnormalized n x n Sylvester Walsh-Hadamard matrix in float32 (n must be a power of 2)."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Sylvester Hadamard requires power-of-2 dimension, got {n}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def build_orthogonal_hadamard(dim: int, seed: int = 30) -> np.ndarray:
    """Build an exact `dim x dim` orthogonal randomized Hadamard matrix `H` (`H @ H.T == I`).

    Supports:
      - Any power of 2 (e.g. `dim = 2048`, `256`, `64`)
      - Any `3 * 2^k` (e.g. `dim = 768 = 3 * 256`), via exact Kronecker product `Q_3 ⊗ H_{dim/3}`
        where `Q_3` is the exact `3x3` orthogonal Helmert matrix.

    Left-multiplies by random Rademacher signs `s in {-1, +1}^dim` (QuaRot/SpinQuant/MxMoE style)
    to break structured axis coherence while preserving exact orthogonality (`H @ H.T == I`).
    """
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim,))

    if dim >= 1 and (dim & (dim - 1)) == 0:
        h_base = _sylvester_hadamard(dim) / math.sqrt(float(dim))
    elif dim % 3 == 0 and ((dim // 3) & ((dim // 3) - 1)) == 0:
        sub = dim // 3
        h_sub = _sylvester_hadamard(sub) / math.sqrt(float(sub))
        q3 = np.array(
            [
                [1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)],
                [1.0 / math.sqrt(2.0), 0.0, -1.0 / math.sqrt(2.0)],
                [1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0)],
            ],
            dtype=np.float32,
        )
        h_base = np.kron(q3, h_sub).astype(np.float32)
    else:
        raise ValueError(f"Unsupported Hadamard dimension {dim}; expected 2^k or 3*2^k")

    # Apply randomized sign flips on input axis: H = diag(signs) @ h_base -> H @ H.T = diag(signs) @ I @ diag(signs) = I
    return (signs[:, None] * h_base).astype(np.float32)


def allocate_nonuniform_layer_budgets(
    freq_scores: np.ndarray,
    mean_k: int,
    min_k: int = 16,
    max_k: int = 96,
) -> np.ndarray:
    """AdapMoE-inspired global frequency-mass non-uniform expert allocator across layers.

    Uses per-layer normalized routing frequency `p_{l,e} = freq[l,e] / sum_e freq[l,e]` (immune to
    single-expert massive-activation L2 norm outliers in early layers L01-L03!) to greedily allocate
    experts to whichever `(layer, next_rank)` carries the highest marginal frequency mass, subject to:
      - `min_k <= K_l <= max_k` for every layer `l`,
      - `sum(K_l) == num_layers * mean_k` (EXACT total expert & RAM conservation!).
    """
    freq = np.asarray(freq_scores, dtype=np.float64)
    if freq.ndim != 2:
        raise ValueError(f"Expected 2D (L, E) freq_scores, got {freq.shape}")
    n_layers, n_experts = freq.shape
    min_k = max(8, min(int(min_k), int(mean_k)))
    max_k = min(n_experts, max(int(max_k), int(mean_k)))

    # Normalize each layer's frequency distribution and sort descending
    row_sums = np.maximum(freq.sum(axis=1, keepdims=True), 1e-12)
    p_sorted = np.sort(freq / row_sums, axis=1)[:, ::-1]

    # Start every layer at min_k, then greedily award remaining budget to the globally largest marginal p_{l, k_l}
    budgets = np.full((n_layers,), min_k, dtype=np.int32)
    total_target = n_layers * int(mean_k)
    remaining = total_target - int(budgets.sum())

    # Collect all candidate marginal gains `(marginal_prob, layer_idx)` for ranks `[min_k, max_k)`
    candidates: list[tuple[float, int]] = []
    for li in range(n_layers):
        for r in range(min_k, max_k):
            candidates.append((float(p_sorted[li, r]), li))
    candidates.sort(key=lambda t: t[0], reverse=True)

    for _prob, li in candidates[:remaining]:
        budgets[li] += 1

    assert int(budgets.sum()) == total_target, f"Budget sum mismatch: {budgets.sum()} != {total_target}"
    assert int(budgets.min()) >= min_k and int(budgets.max()) <= max_k
    return budgets


def select_ordered_kept_experts(
    reap_scores: np.ndarray,
    k_per_layer: int | np.ndarray,
) -> list[np.ndarray]:
    """For each layer, select top-`K_l` expert IDs sorted by DESCENDING REAP importance.

    Keeping descending REAP order ensures indices `0..k_hi-1` are ALWAYS the highest-saliency
    experts (automatically protecting massive-activation outlier experts at L01-L03 & L47 in
    higher precision for Mixed-Precision packs!).
    """
    scores = np.asarray(reap_scores, dtype=np.float64)
    n_layers = scores.shape[0]
    if np.ndim(k_per_layer) == 0:
        ks = np.full((n_layers,), int(k_per_layer), dtype=np.int32)
    else:
        ks = np.asarray(k_per_layer, dtype=np.int32)
        if ks.shape != (n_layers,):
            raise ValueError(f"k_per_layer shape {ks.shape} != ({n_layers},)")

    out: list[np.ndarray] = []
    for li in range(n_layers):
        k = int(ks[li])
        order = np.argsort(-scores[li], kind="mergesort")[:k]
        out.append(order.astype(np.int32))
    return out


def affine_quant_bits_per_param(bits: int, group_size: int, scale_bias_bits: int = 32) -> float:
    """Effective bits per weight for MLX affine quantization (weight + bf16 scale + bf16 bias per group)."""
    return float(bits) + float(scale_bias_bits) / float(group_size)


def estimate_qwen3_pack_gb(
    tiers: list[tuple[float, int, int]],
    *,
    num_layers: int = 48,
    hidden_size: int = 2048,
    moe_intermediate_size: int = 768,
    non_expert_gb: float = 0.86,
) -> float:
    """Estimate exact GB footprint of a Qwen3-30B-A3B pack with one or more `(mean_experts, bits, group_size)` tiers."""
    params_per_expert = num_layers * 3 * hidden_size * moe_intermediate_size
    expert_bytes = 0.0
    for mean_e, bits, gsize in tiers:
        eff_bpp = affine_quant_bits_per_param(bits, gsize)
        expert_bytes += float(mean_e) * float(params_per_expert) * (eff_bpp / 8.0)
    return round(non_expert_gb + expert_bytes / 1e9, 3)


def summarize_layer_budget_stats(budgets: np.ndarray) -> dict[str, Any]:
    """Summarize non-uniform per-layer expert allocation."""
    b = np.asarray(budgets, dtype=np.int32)
    return {
        "mean_k": round(float(b.mean()), 2),
        "min_k": int(b.min()),
        "max_k": int(b.max()),
        "std_k": round(float(b.std()), 2),
        "early_0_7_mean": round(float(b[:8].mean()), 2),
        "mid_8_39_mean": round(float(b[8:40].mean()), 2),
        "late_40_47_mean": round(float(b[40:].mean()), 2),
        "per_layer": [int(x) for x in b.tolist()],
    }
