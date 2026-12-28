"""Unit tests for EXP-030 orthogonal Hadamard transforms, AdapMoE non-uniform budgets, and exact byte math."""

from __future__ import annotations

import numpy as np
import pytest

from jepa_lm.exp030_quant_ops import (
    allocate_nonuniform_layer_budgets,
    build_orthogonal_hadamard,
    estimate_qwen3_pack_gb,
    select_ordered_kept_experts,
    summarize_layer_budget_stats,
)


def _fake_affine_quant_dequant(w: np.ndarray, bits: int, group_size: int) -> np.ndarray:
    """Pure-NumPy symmetric/affine group quantize-dequantize matching MLX affine quantization."""
    orig_shape = w.shape
    w2 = w.reshape(-1, group_size).astype(np.float32)
    w_min = w2.min(axis=-1, keepdims=True)
    w_max = w2.max(axis=-1, keepdims=True)
    levels = float((1 << bits) - 1)
    scale = np.maximum((w_max - w_min) / levels, 1e-8)
    q = np.clip(np.round((w2 - w_min) / scale), 0.0, levels)
    deq = q * scale + w_min
    return deq.reshape(orig_shape)


def test_hadamard_exact_orthogonality_2048_and_768() -> None:
    for dim in (64, 256, 768, 2048):
        h = build_orthogonal_hadamard(dim, seed=30)
        assert h.shape == (dim, dim)
        gram = h @ h.T
        err = float(np.max(np.abs(gram - np.eye(dim, dtype=np.float32))))
        assert err < 1e-4, f"Hadamard dim={dim} not orthogonal: max_err={err}"


def test_hadamard_swiglu_exact_mathematical_invariance() -> None:
    """Verify `(x @ H_in) @ (W @ H_in).T` and `(h @ H_mid) @ (W_d @ H_mid).T` reproduce exact SwiGLU!"""
    rng = np.random.default_rng(7)
    d_in, d_mid = 256, 192  # 192 = 3 * 64 mirrors 768 = 3 * 256!
    h_in = build_orthogonal_hadamard(d_in, seed=101)
    h_mid = build_orthogonal_hadamard(d_mid, seed=202)

    x = rng.normal(0.0, 1.0, size=(5, d_in)).astype(np.float32)
    w_g = rng.normal(0.0, 0.2, size=(d_mid, d_in)).astype(np.float32)
    w_u = rng.normal(0.0, 0.2, size=(d_mid, d_in)).astype(np.float32)
    w_d = rng.normal(0.0, 0.2, size=(d_in, d_mid)).astype(np.float32)

    # Exact unrotated SwiGLU
    g_ref = x @ w_g.T
    u_ref = x @ w_u.T
    h_ref = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref
    y_ref = h_ref @ w_d.T

    # Exact rotated SwiGLU
    x_rot = x @ h_in
    w_g_rot = w_g @ h_in
    w_u_rot = w_u @ h_in
    w_d_rot = w_d @ h_mid
    g_rot = x_rot @ w_g_rot.T
    u_rot = x_rot @ w_u_rot.T
    h_act = (g_rot / (1.0 + np.exp(-g_rot))) * u_rot
    y_rot = (h_act @ h_mid) @ w_d_rot.T

    max_diff = float(np.max(np.abs(y_ref - y_rot)))
    assert max_diff < 1e-4, f"Hadamard SwiGLU invariance failed: max_diff={max_diff}"


def test_hadamard_slashing_2bit_outlier_quantization_mse() -> None:
    """On heavy-tailed outlier weights (like SwiGLU down_proj), 2-bit + Hadamard must beat plain 2-bit."""
    rng = np.random.default_rng(42)
    d_out, d_in = 128, 768
    w = rng.normal(0.0, 0.05, size=(d_out, d_in)).astype(np.float32)
    # Inject classic LLM outlier channels (15x larger magnitude)
    w[:, [7, 19, 300, 511]] *= 15.0
    x = rng.normal(0.0, 1.0, size=(16, d_in)).astype(np.float32)
    y_true = x @ w.T

    # Plain 2-bit (g=32)
    w_q_plain = _fake_affine_quant_dequant(w, bits=2, group_size=32)
    mse_plain = float(np.mean((y_true - x @ w_q_plain.T) ** 2))

    # Hadamard 2-bit (g=32)
    h = build_orthogonal_hadamard(d_in, seed=30)
    w_rot_q = _fake_affine_quant_dequant(w @ h, bits=2, group_size=32)
    mse_had = float(np.mean((y_true - (x @ h) @ w_rot_q.T) ** 2))

    # On 4 heavy-tailed outlier channels (15x), Hadamard spreads dynamic range and slashes MSE nearly 2x!
    assert mse_had < mse_plain * 0.60, f"Expected substantial MSE reduction from Hadamard, got plain={mse_plain:.6f} had={mse_had:.6f}"


def test_nonuniform_layer_budget_allocator_conserves_total_and_allocates_to_flat_layers() -> None:
    """AdapMoE allocator must conserve exact total experts and give MORE experts to flat/high-entropy layers."""
    n_layers, n_exp = 48, 128
    freq = np.zeros((n_layers, n_exp), dtype=np.float32)
    # Layers 0..23: flat/high-entropy (need more experts!)
    for li in range(24):
        freq[li] = np.linspace(1.5, 0.5, n_exp)
    # Layers 24..47: spiky/concentrated (top 16 experts carry almost all mass!)
    for li in range(24, 48):
        freq[li, :16] = 10.0
        freq[li, 16:] = 0.05

    budgets = allocate_nonuniform_layer_budgets(freq, mean_k=48, min_k=16, max_k=96)
    assert budgets.shape == (48,)
    assert int(budgets.sum()) == 48 * 48
    assert int(budgets.min()) >= 16 and int(budgets.max()) <= 96
    assert float(budgets[:24].mean()) > float(budgets[24:].mean()) + 20.0

    stats = summarize_layer_budget_stats(budgets)
    assert stats["mean_k"] == 48.0
    assert stats["early_0_7_mean"] > stats["late_40_47_mean"]


def test_select_ordered_kept_experts_preserves_descending_reap_rank() -> None:
    scores = np.array([[0.1, 9.5, 0.2, 3.3, 1.1], [5.0, 0.1, 8.0, 2.0, 0.3]], dtype=np.float32)
    kept = select_ordered_kept_experts(scores, np.array([3, 2], dtype=np.int32))
    assert kept[0].tolist() == [1, 3, 4]
    assert kept[1].tolist() == [2, 0]


def test_exact_pack_gb_iso_matchups() -> None:
    # Full 128 @ 4-bit (g=64) should match Qwen3-30B-A3B 17.17 GB
    assert abs(estimate_qwen3_pack_gb([(128, 4, 64)]) - 17.17) < 0.1
    # Matchup 1 (~6.98 GB): 48@4b vs 16@4b + 48@2b(g32)
    gb_48_4b = estimate_qwen3_pack_gb([(48, 4, 64)])
    gb_64_mix = estimate_qwen3_pack_gb([(16, 4, 64), (48, 2, 32)])
    assert abs(gb_48_4b - gb_64_mix) < 0.05
    # Matchup 2 (~5.62 GB): 48@3b(g64) vs 16@4b + 32@2b(g32)
    gb_48_3b = estimate_qwen3_pack_gb([(48, 3, 64)])
    gb_48_mix = estimate_qwen3_pack_gb([(16, 4, 64), (32, 2, 32)])
    assert abs(gb_48_3b - gb_48_mix) < 0.05
    # Matchup 3 (~4.94 GB): 32@4b vs 48@2b(g32) vs 12@4b + 36@2b(g64)
    gb_32_4b = estimate_qwen3_pack_gb([(32, 4, 64)])
    gb_48_2b = estimate_qwen3_pack_gb([(48, 2, 32)])
    gb_48_mix_494 = estimate_qwen3_pack_gb([(12, 4, 64), (36, 2, 64)])
    assert abs(gb_32_4b - gb_48_2b) < 0.05
    assert abs(gb_32_4b - gb_48_mix_494) < 0.05
