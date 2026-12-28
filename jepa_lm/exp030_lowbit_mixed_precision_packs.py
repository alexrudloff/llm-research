"""EXP-030: Stacking Ultra-Low-Bit (3-bit / 2-bit), Orthogonal Hadamard Rotations, REAP Mixed-Precision
(HOBBIT / MxMoE), and AdapMoE Non-Uniform Layer Budgets onto Single-Task Specialist MoE Packs (MLX Metal).

Answers Unknown #4 on our Frontier-on-a-Laptop roadmap (`Qwen3-30B-A3B`: `61.1 GB` BF16 / `17.18 GB` 4-bit ->
`4.94-6.98 GB` total RAM, `8.8x-12.4x` vs BF16!) using 3 strictly iso-GB head-to-head matchups:
  - Pure Quantization Controls (`128/128` experts):
      * `full128_4bit` (17.18 GB)
      * `full128_3bit_g64_plain` (13.55 GB)
      * `full128_2bit_g32_plain` (11.73 GB) vs `full128_2bit_g32_hadamard` (11.73 GB) [isolates Hadamard gain!]
  - Iso-GB Tier 1 (`~6.98 GB`, `8.8x` vs BF16 — 16 GB laptop sweet spot):
      * `spec48_4bit` (48 experts @ 4-bit)
      * `spec48_nonuniform_4bit` (AdapMoE freq-allocated mean=48 experts @ 4-bit)
      * `spec64_mix_16x4b_48x2b_g32_had` (HOBBIT/MxMoE: 16 hot @ 4-bit + 48 warm @ 2-bit g=32 Hadamard = 64 experts!)
  - Iso-GB Tier 2 (`~5.62 GB`, `10.9x` vs BF16 — breaking the 10x compression barrier!):
      * `spec48_3bit_g64_hadamard` (48 experts @ 3-bit g=64 + Hadamard)
      * `spec48_mix_16x4b_32x2b_g32_had` (16 hot @ 4-bit + 32 warm @ 2-bit g=32 + Hadamard)
  - Iso-GB Tier 3 (`~4.94 GB`, `12.4x` vs BF16 — 8 GB laptop / edge tier!):
      * `spec32_4bit` (32 experts @ 4-bit)
      * `spec32_nonuniform_4bit` (AdapMoE freq-allocated mean=32 experts @ 4-bit)
      * `spec48_2bit_g32_plain` (48 experts @ 2-bit g=32 plain)
      * `spec48_2bit_g32_hadamard` (48 experts @ 2-bit g=32 + Hadamard)
      * `spec48_mix_12x4b_36x2b_g64_had` (12 hot @ 4-bit + 36 warm @ 2-bit g=64 + Hadamard)

Honest note: re-quantizing from the locally cached 4-bit checkpoint (`g=64`) is a conservative LOWER BOUND
on quantizing directly from BF16 weights (and proves zero-BF16-download on-device recompression!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_OMLX_RESOURCES = os.environ.get("OMLX_RESOURCES", "/Applications/oMLX.app/Contents/Resources")
if Path(_OMLX_RESOURCES).exists() and _OMLX_RESOURCES not in sys.path:
    sys.path.insert(0, _OMLX_RESOURCES)

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load as mlx_load
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, _gather_sort, _scatter_unsort

from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.exp024_benchmarks import (
    answers_match,
    build_extended_world_knowledge_suite,
    extract_final_answer,
    load_math_benchmarks_from_json,
)
from jepa_lm.exp024_moe_strip_and_cartridges import (
    MATH_SYS,
    evaluate_world_facts,
    format_chat_ids,
    greedy_generate_batched,
    model_weight_nbytes,
)
from jepa_lm.exp025_frontier_bench import verify_python_solution
from jepa_lm.exp028_modular_moe_skill_atlas import CODE_SYS, evaluate_prose_ppl_qwen3
from jepa_lm.exp028_skill_atlas_bench import (
    build_extended_python_coding_bench_40,
    build_heldout_prose_eval_40,
)
from jepa_lm.exp030_quant_ops import (
    allocate_nonuniform_layer_budgets,
    build_orthogonal_hadamard,
    select_ordered_kept_experts,
    summarize_layer_budget_stats,
)


EVAL_DOMAINS: tuple[str, ...] = ("math", "code", "world_facts", "prose")


# =============================================================================
# 1. Native MLX Hadamard-Rotated SwitchGLU & Mixed-Precision Dual-Tier MoE Block
# =============================================================================


def _slice_qlinear_rows(qlinear: nn.Module, keep: mx.array) -> nn.Module:
    """Return a lightweight sliced copy of an MLX QuantizedLinear / Linear gate (axis 0 = experts)."""
    out_dims = int(keep.shape[0])
    if hasattr(qlinear, "scales") and qlinear.scales is not None:
        in_dims = int(qlinear.scales.shape[-1] * qlinear.group_size)
        g = nn.QuantizedLinear(
            in_dims,
            out_dims,
            bias=("bias" in qlinear and qlinear.bias is not None),
            group_size=qlinear.group_size,
            bits=qlinear.bits,
            mode=getattr(qlinear, "mode", "affine"),
        )
        g.weight = qlinear.weight[keep]
        g.scales = qlinear.scales[keep]
        if getattr(qlinear, "biases", None) is not None:
            g.biases = qlinear.biases[keep]
        if "bias" in qlinear and qlinear.bias is not None:
            g.bias = qlinear.bias[keep]
        return g
    in_dims = int(qlinear.weight.shape[-1])
    g = nn.Linear(in_dims, out_dims, bias=("bias" in qlinear and qlinear.bias is not None))
    g.weight = qlinear.weight[keep]
    if "bias" in qlinear and qlinear.bias is not None:
        g.bias = qlinear.bias[keep]
    return g


def _build_qswitch_linear_from_orig(
    orig_proj: QuantizedSwitchLinear,
    keep: mx.array,
    *,
    bits: int,
    group_size: int,
    hadamard: mx.array | None = None,
) -> QuantizedSwitchLinear:
    """Slice `keep` experts from original 4-bit QuantizedSwitchLinear and optionally rotate + re-quantize."""
    n_keep = int(keep.shape[0])
    in_dims = int(orig_proj.input_dims)
    out_dims = int(orig_proj.output_dims)

    # Fast exact zero-dequant path when bitwidth, group_size, and rotation match original!
    if bits == orig_proj.bits and group_size == orig_proj.group_size and hadamard is None:
        ql = QuantizedSwitchLinear(
            in_dims,
            out_dims,
            n_keep,
            bias=("bias" in orig_proj and orig_proj.bias is not None),
            group_size=orig_proj.group_size,
            bits=orig_proj.bits,
            mode=orig_proj.mode,
        )
        ql.weight = orig_proj.weight[keep]
        ql.scales = orig_proj.scales[keep]
        ql.biases = orig_proj.biases[keep] if getattr(orig_proj, "biases", None) is not None else None
        if "bias" in orig_proj and orig_proj.bias is not None:
            ql.bias = orig_proj.bias[keep]
        return ql

    # Dequantize sliced experts in float32 -> optional exact orthogonal Hadamard right-multiply -> affine quantize!
    w_s = orig_proj.weight[keep]
    sc_s = orig_proj.scales[keep]
    bi_s = orig_proj.biases[keep] if getattr(orig_proj, "biases", None) is not None else None
    w_fp = mx.dequantize(
        w_s,
        sc_s,
        bi_s,
        group_size=orig_proj.group_size,
        bits=orig_proj.bits,
        mode=orig_proj.mode,
        dtype=mx.float32,
    )
    if hadamard is not None:
        # Rotate along input axis (axis=-1): (K, O, I) @ (I, I) -> exact orthogonal invariance!
        w_fp = w_fp @ hadamard

    w_bf16 = w_fp.astype(mx.bfloat16)
    ql = QuantizedSwitchLinear(
        in_dims,
        out_dims,
        n_keep,
        bias=("bias" in orig_proj and orig_proj.bias is not None),
        group_size=group_size,
        bits=bits,
        mode="affine",
    )
    qw, qsc, qbi = mx.quantize(w_bf16, group_size=group_size, bits=bits, mode="affine")
    ql.weight = qw
    ql.scales = qsc
    ql.biases = qbi
    if "bias" in orig_proj and orig_proj.bias is not None:
        ql.bias = orig_proj.bias[keep]
    return ql


class HadamardSwitchGLU(nn.Module):
    """SwitchGLU supporting optional online orthogonal Hadamard input & post-SiLU rotations."""

    def __init__(
        self,
        gate_proj: QuantizedSwitchLinear,
        up_proj: QuantizedSwitchLinear,
        down_proj: QuantizedSwitchLinear,
        activation: Any,
        *,
        h_in: mx.array | None = None,
        h_mid: mx.array | None = None,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.activation = activation
        # Non-parameter buffers (underscore prefix excluded from `model.parameters()` weight byte count!)
        self._h_in = h_in
        self._h_mid = h_mid

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        if self._h_in is not None:
            x = x @ self._h_in.astype(x.dtype)
        x = mx.expand_dims(x, (-2, -3))

        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)

        x_up = self.up_proj(x, idx, sorted_indices=do_sort)
        x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)
        h = self.activation(x_up, x_gate)
        if self._h_mid is not None:
            h = h @ self._h_mid.astype(h.dtype)
        out = self.down_proj(h, idx, sorted_indices=do_sort)

        if do_sort:
            out = _scatter_unsort(out, inv_order, indices.shape)
        return out.squeeze(-2)


class CustomTieredMoEBlock(nn.Module):
    """Drop-in replacement for Qwen3MoeSparseMoeBlock supporting:
      - Single-tier uniform (4-bit / 3-bit / 2-bit, plain or Hadamard)
      - Dual-tier HOBBIT/MxMoE REAP Mixed-Precision (`k_hi` hot experts in Tier 1 + `k_lo` warm experts in Tier 2)
    Zero host syncs in `__call__`, 100% async Metal graph execution!
    """

    def __init__(
        self,
        gate: nn.Module,
        top_k: int,
        norm_topk_prob: bool,
        hi_mlp: HadamardSwitchGLU,
        k_hi: int,
        lo_mlp: HadamardSwitchGLU | None = None,
    ) -> None:
        super().__init__()
        self.gate = gate
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.hi_mlp = hi_mlp
        self.k_hi = int(k_hi)
        self.lo_mlp = lo_mlp
        self.num_experts = int(k_hi + (lo_mlp.gate_proj.num_experts if lo_mlp is not None else 0))

    def __call__(self, x: mx.array) -> mx.array:
        gates = self.gate(x)
        gates = mx.softmax(gates, axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        if self.lo_mlp is None:
            y = self.hi_mlp(x, inds)
            return (y * scores[..., None]).sum(axis=-2).astype(y.dtype)

        # Dual-tier mixed precision: route `inds < k_hi` to Tier-1 (4-bit) & `inds >= k_hi` to Tier-2 (2/3-bit Hadamard)!
        is_hi = inds < self.k_hi
        hi_inds = mx.where(is_hi, inds, 0)
        hi_scores = mx.where(is_hi, scores, mx.array(0.0, dtype=scores.dtype))
        lo_inds = mx.where(is_hi, 0, inds - self.k_hi)
        lo_scores = mx.where(is_hi, mx.array(0.0, dtype=scores.dtype), scores)

        y_hi = (self.hi_mlp(x, hi_inds) * hi_scores[..., None]).sum(axis=-2)
        y_lo = (self.lo_mlp(x, lo_inds) * lo_scores[..., None]).sum(axis=-2)
        return (y_hi + y_lo).astype(x.dtype)


def build_arm_moe_layers(
    orig_mlps: list[Any],
    kept_ordered_per_layer: list[np.ndarray],
    *,
    k_hi: int | None,
    hi_bits: int,
    hi_group_size: int,
    hi_hadamard: bool,
    lo_bits: int = 2,
    lo_group_size: int = 32,
    lo_hadamard: bool = True,
    h_in_f32: mx.array,
    h_mid_f32: mx.array,
    h_in_bf16: mx.array,
    h_mid_bf16: mx.array,
) -> list[CustomTieredMoEBlock]:
    """Construct all 48 layer MoE blocks for a given arm spec directly from `orig_mlps`."""
    blocks: list[CustomTieredMoEBlock] = []
    for li, orig in enumerate(orig_mlps):
        kept_np = kept_ordered_per_layer[li]
        k_tot = int(kept_np.shape[0])
        keep_all = mx.array(kept_np, dtype=mx.int32)
        gate_s = _slice_qlinear_rows(orig.gate, keep_all)
        orig_sw = orig.switch_mlp

        if k_hi is None or k_hi >= k_tot:
            # Single-tier uniform arm
            hi_h_in_q = h_in_f32 if hi_hadamard else None
            hi_h_mid_q = h_mid_f32 if hi_hadamard else None
            hi_mlp = HadamardSwitchGLU(
                _build_qswitch_linear_from_orig(orig_sw.gate_proj, keep_all, bits=hi_bits, group_size=hi_group_size, hadamard=hi_h_in_q),
                _build_qswitch_linear_from_orig(orig_sw.up_proj, keep_all, bits=hi_bits, group_size=hi_group_size, hadamard=hi_h_in_q),
                _build_qswitch_linear_from_orig(orig_sw.down_proj, keep_all, bits=hi_bits, group_size=hi_group_size, hadamard=hi_h_mid_q),
                orig_sw.activation,
                h_in=(h_in_bf16 if hi_hadamard else None),
                h_mid=(h_mid_bf16 if hi_hadamard else None),
            )
            blk = CustomTieredMoEBlock(gate_s, orig.top_k, orig.norm_topk_prob, hi_mlp, k_hi=k_tot, lo_mlp=None)
        else:
            # Dual-tier HOBBIT/MxMoE REAP Mixed-Precision arm
            k_h = int(min(k_hi, k_tot))
            keep_hi = mx.array(kept_np[:k_h], dtype=mx.int32)
            keep_lo = mx.array(kept_np[k_h:], dtype=mx.int32)

            hi_h_in_q = h_in_f32 if hi_hadamard else None
            hi_h_mid_q = h_mid_f32 if hi_hadamard else None
            lo_h_in_q = h_in_f32 if lo_hadamard else None
            lo_h_mid_q = h_mid_f32 if lo_hadamard else None

            hi_mlp = HadamardSwitchGLU(
                _build_qswitch_linear_from_orig(orig_sw.gate_proj, keep_hi, bits=hi_bits, group_size=hi_group_size, hadamard=hi_h_in_q),
                _build_qswitch_linear_from_orig(orig_sw.up_proj, keep_hi, bits=hi_bits, group_size=hi_group_size, hadamard=hi_h_in_q),
                _build_qswitch_linear_from_orig(orig_sw.down_proj, keep_hi, bits=hi_bits, group_size=hi_group_size, hadamard=hi_h_mid_q),
                orig_sw.activation,
                h_in=(h_in_bf16 if hi_hadamard else None),
                h_mid=(h_mid_bf16 if hi_hadamard else None),
            )
            lo_mlp = HadamardSwitchGLU(
                _build_qswitch_linear_from_orig(orig_sw.gate_proj, keep_lo, bits=lo_bits, group_size=lo_group_size, hadamard=lo_h_in_q),
                _build_qswitch_linear_from_orig(orig_sw.up_proj, keep_lo, bits=lo_bits, group_size=lo_group_size, hadamard=lo_h_in_q),
                _build_qswitch_linear_from_orig(orig_sw.down_proj, keep_lo, bits=lo_bits, group_size=lo_group_size, hadamard=lo_h_mid_q),
                orig_sw.activation,
                h_in=(h_in_bf16 if lo_hadamard else None),
                h_mid=(h_mid_bf16 if lo_hadamard else None),
            )
            blk = CustomTieredMoEBlock(gate_s, orig.top_k, orig.norm_topk_prob, hi_mlp, k_hi=k_h, lo_mlp=lo_mlp)

        # Force evaluation layer-by-layer so transient float32 dequantized tensors are freed immediately!
        mx.eval(blk.parameters())
        blocks.append(blk)
    mx.clear_cache()
    return blocks


def install_mlps(model: Any, mlps: list[Any]) -> None:
    for li, m in enumerate(mlps):
        model.model.layers[li].mlp = m


def verify_metal_parity(
    model: Any,
    orig_mlps: list[Any],
    tokenizer: Any,
    kept_sample: list[np.ndarray],
    h_in_f32: mx.array,
    h_mid_f32: mx.array,
    h_in_bf16: mx.array,
    h_mid_bf16: mx.array,
) -> dict[str, Any]:
    """Verify bit-exact dual-tier `CustomTieredMoEBlock` split parity AND Hadamard 4-bit invariance on Metal!"""
    test_ids = mx.array([format_chat_ids(tokenizer, "Compute 23 * 19 + 7 step by step.")], dtype=mx.int32)

    # 1. Build single-tier 4-bit reference on `kept_sample` (48/128 experts)
    ref_blocks = build_arm_moe_layers(
        orig_mlps, kept_sample, k_hi=None, hi_bits=4, hi_group_size=64, hi_hadamard=False,
        h_in_f32=h_in_f32, h_mid_f32=h_mid_f32, h_in_bf16=h_in_bf16, h_mid_bf16=h_mid_bf16,
    )
    install_mlps(model, ref_blocks)
    lg_ref = model(test_ids)[:, -1, :]
    mx.eval(lg_ref)

    # 2. Build dual-tier 16@4-bit + 32@4-bit split on the EXACT SAME `kept_sample` -> MUST match to ~0.000!
    split_blocks = build_arm_moe_layers(
        orig_mlps, kept_sample, k_hi=16, hi_bits=4, hi_group_size=64, hi_hadamard=False,
        lo_bits=4, lo_group_size=64, lo_hadamard=False,
        h_in_f32=h_in_f32, h_mid_f32=h_mid_f32, h_in_bf16=h_in_bf16, h_mid_bf16=h_mid_bf16,
    )
    install_mlps(model, split_blocks)
    lg_split = model(test_ids)[:, -1, :]
    mx.eval(lg_split)

    # 1. Single-layer 1-ULP bfloat16 parity check on Layer 0 (`k_hi=16` split vs single-tier)
    x_l0 = mx.random.normal((1, 8, 2048)).astype(mx.bfloat16) * 0.1
    y_l0_ref = ref_blocks[0](x_l0)
    y_l0_spl = split_blocks[0](x_l0)
    mx.eval(y_l0_ref, y_l0_spl)
    l0_mean_abs = float(mx.mean(mx.abs(y_l0_ref - y_l0_spl)).item())
    l0_max_abs = float(mx.max(mx.abs(y_l0_ref - y_l0_spl)).item())

    split_diff = float(mx.max(mx.abs(lg_ref - lg_split)).item())
    split_mean_diff = float(mx.mean(mx.abs(lg_ref - lg_split)).item())
    split_argmax = bool(int(mx.argmax(lg_ref, axis=-1).item()) == int(mx.argmax(lg_split, axis=-1).item()))

    # 3. Verify single-layer exact Hadamard invariance in float32 (no re-quant)
    x_probe = mx.random.normal((2, 8, 2048)).astype(mx.float32) * 0.1
    orig0 = orig_mlps[0].switch_mlp
    k0 = mx.array(kept_sample[0][:8], dtype=mx.int32)
    w_g = mx.dequantize(orig0.gate_proj.weight[k0], orig0.gate_proj.scales[k0], orig0.gate_proj.biases[k0], group_size=64, bits=4, dtype=mx.float32)
    w_u = mx.dequantize(orig0.up_proj.weight[k0], orig0.up_proj.scales[k0], orig0.up_proj.biases[k0], group_size=64, bits=4, dtype=mx.float32)
    w_d = mx.dequantize(orig0.down_proj.weight[k0], orig0.down_proj.scales[k0], orig0.down_proj.biases[k0], group_size=64, bits=4, dtype=mx.float32)
    # Expert 0 exact SwiGLU vs Hadamard SwiGLU
    g0 = x_probe @ w_g[0].T
    u0 = x_probe @ w_u[0].T
    y_plain = (nn.silu(g0) * u0) @ w_d[0].T
    x_rot = x_probe @ h_in_f32
    g1 = x_rot @ (w_g[0] @ h_in_f32).T
    u1 = x_rot @ (w_u[0] @ h_in_f32).T
    y_had = ((nn.silu(g1) * u1) @ h_mid_f32) @ (w_d[0] @ h_mid_f32).T
    had_err = float(mx.max(mx.abs(y_plain - y_had)).item())
    had_rel = float(had_err / max(float(mx.max(mx.abs(y_plain)).item()), 1e-6))

    # Restore original MLPs
    install_mlps(model, orig_mlps)
    del ref_blocks, split_blocks
    mx.clear_cache()

    res = {
        "l0_dual_tier_mean_abs_diff": round(l0_mean_abs, 6),
        "l0_dual_tier_max_abs_diff": round(l0_max_abs, 6),
        "full48_dual_tier_mean_logit_diff": round(split_mean_diff, 4),
        "full48_dual_tier_max_logit_diff": round(split_diff, 4),
        "full48_dual_tier_argmax_match": split_argmax,
        "hadamard_fp32_swiglu_max_diff": round(had_err, 6),
        "hadamard_fp32_swiglu_rel_err": round(had_rel, 6),
    }
    print(f"[PARITY CHECK] {res}", flush=True)
    assert l0_mean_abs < 1e-4 and split_argmax, f"Dual-tier split parity FAILED: {res}"
    assert had_err < 1e-3 and had_rel < 5e-3, f"Hadamard fp32 parity FAILED: {res}"
    return res


# =============================================================================
# 2. Domain Evaluator (1 Domain at a Time for Fast Specialist Pack Evaluation!)
# =============================================================================


def eval_single_domain(
    model: Any,
    tokenizer: Any,
    domain: str,
    gsm_test: list[dict[str, str]],
    math_test: list[dict[str, str]],
    code_bench_40: list[dict[str, str]],
    facts_core_60: list[dict[str, str]],
    facts_lt_60: list[dict[str, str]],
    prose_eval_40: list[str],
    batch_size: int = 16,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if domain == "math":
        gp = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in gsm_test]
        gt, gtps = greedy_generate_batched(model, tokenizer, gp, max_tokens=512, batch_size=batch_size)
        g_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(gt, gsm_test))
        mp = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in math_test]
        mt, mtps = greedy_generate_batched(model, tokenizer, mp, max_tokens=768, batch_size=batch_size)
        m_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(mt, math_test))
        out["gsm8k_acc"] = round(g_ok / max(len(gsm_test), 1), 4)
        out["math500_acc"] = round(m_ok / max(len(math_test), 1), 4)
        out["math_tps"] = round(0.5 * (gtps + mtps), 1)
    elif domain == "code":
        cp = [format_chat_ids(tokenizer, c["prompt"], CODE_SYS) for c in code_bench_40]
        ct, ctps = greedy_generate_batched(model, tokenizer, cp, max_tokens=576, batch_size=batch_size)
        c_flags = [int(verify_python_solution(t, c["tests"])) for t, c in zip(ct, code_bench_40)]
        out["code_40_pass1"] = round(sum(c_flags) / max(len(code_bench_40), 1), 4)
        out["code_core25_pass1"] = round(sum(c_flags[:25]) / 25.0, 4)
        out["code_hard15_pass1"] = round(sum(c_flags[25:]) / 15.0, 4)
        out["code_tps"] = round(ctps, 1)
    elif domain == "world_facts":
        fc = evaluate_world_facts(model, tokenizer, facts_core_60)
        fl = evaluate_world_facts(model, tokenizer, facts_lt_60)
        out["facts_core_60_acc"] = fc["acc"]
        out["facts_longtail_60_acc"] = fl["acc"]
        out["facts_120_acc"] = round(0.5 * (fc["acc"] + fl["acc"]), 4)
        out["facts_120_nll"] = round(0.5 * (fc["nll"] + fl["nll"]), 4)
    elif domain == "prose":
        out.update(evaluate_prose_ppl_qwen3(model, tokenizer, prose_eval_40))
    mx.clear_cache()
    return out


# =============================================================================
# 3. Full 13-Arm Iso-GB Benchmark Runner
# =============================================================================


ARM_SPECS: list[dict[str, Any]] = [
    # Pure Quantization Controls (128/128 experts, zero carving)
    {"name": "full128_4bit", "mode": "full", "k": 128, "k_hi": None, "hi_bits": 4, "hi_g": 64, "hi_had": False},
    {"name": "full128_3bit_g64_plain", "mode": "full", "k": 128, "k_hi": None, "hi_bits": 3, "hi_g": 64, "hi_had": False},
    {"name": "full128_2bit_g32_plain", "mode": "full", "k": 128, "k_hi": None, "hi_bits": 2, "hi_g": 32, "hi_had": False},
    {"name": "full128_2bit_g32_hadamard", "mode": "full", "k": 128, "k_hi": None, "hi_bits": 2, "hi_g": 32, "hi_had": True},
    # Iso-GB Tier 1 (~6.98 GB, 8.8x vs BF16 — 16 GB laptop sweet spot)
    {"name": "spec48_4bit", "mode": "spec_uniform", "k": 48, "k_hi": None, "hi_bits": 4, "hi_g": 64, "hi_had": False},
    {"name": "spec48_nonuniform_4bit", "mode": "spec_nonuniform", "k": 48, "min_k": 24, "max_k": 80, "k_hi": None, "hi_bits": 4, "hi_g": 64, "hi_had": False},
    {"name": "spec64_mix_16x4b_48x2b_g32_had", "mode": "spec_uniform", "k": 64, "k_hi": 16, "hi_bits": 4, "hi_g": 64, "hi_had": False, "lo_bits": 2, "lo_g": 32, "lo_had": True},
    # Iso-GB Tier 2 (~5.62 GB, 10.9x vs BF16 — breaking 10x compression!)
    {"name": "spec48_3bit_g64_hadamard", "mode": "spec_uniform", "k": 48, "k_hi": None, "hi_bits": 3, "hi_g": 64, "hi_had": True},
    {"name": "spec48_mix_16x4b_32x2b_g32_had", "mode": "spec_uniform", "k": 48, "k_hi": 16, "hi_bits": 4, "hi_g": 64, "hi_had": False, "lo_bits": 2, "lo_g": 32, "lo_had": True},
    # Iso-GB Tier 3 (~4.94 GB, 12.4x vs BF16 — 8 GB laptop / edge tier!)
    {"name": "spec32_4bit", "mode": "spec_uniform", "k": 32, "k_hi": None, "hi_bits": 4, "hi_g": 64, "hi_had": False},
    {"name": "spec32_nonuniform_4bit", "mode": "spec_nonuniform", "k": 32, "min_k": 16, "max_k": 64, "k_hi": None, "hi_bits": 4, "hi_g": 64, "hi_had": False},
    {"name": "spec48_2bit_g32_plain", "mode": "spec_uniform", "k": 48, "k_hi": None, "hi_bits": 2, "hi_g": 32, "hi_had": False},
    {"name": "spec48_2bit_g32_hadamard", "mode": "spec_uniform", "k": 48, "k_hi": None, "hi_bits": 2, "hi_g": 32, "hi_had": True},
    {"name": "spec48_mix_12x4b_36x2b_g64_had", "mode": "spec_uniform", "k": 48, "k_hi": 12, "hi_bits": 4, "hi_g": 64, "hi_had": False, "lo_bits": 2, "lo_g": 64, "lo_had": True},
    # Part B Surgical Ablations (Plain vs Hadamard on Protected-Outlier Mixed Precision & 3-bit + 10.0x 4+3-bit Champion!)
    {"name": "spec48_3bit_g64_plain", "mode": "spec_uniform", "k": 48, "k_hi": None, "hi_bits": 3, "hi_g": 64, "hi_had": False},
    {"name": "spec64_mix_16x4b_48x2b_g32_plain", "mode": "spec_uniform", "k": 64, "k_hi": 16, "hi_bits": 4, "hi_g": 64, "hi_had": False, "lo_bits": 2, "lo_g": 32, "lo_had": False},
    {"name": "spec48_mix_12x4b_36x2b_g64_plain", "mode": "spec_uniform", "k": 48, "k_hi": 12, "hi_bits": 4, "hi_g": 64, "hi_had": False, "lo_bits": 2, "lo_g": 64, "lo_had": False},
    {"name": "spec48_mix_16x4b_32x3b_g64_had", "mode": "spec_uniform", "k": 48, "k_hi": 16, "hi_bits": 4, "hi_g": 64, "hi_had": False, "lo_bits": 3, "lo_g": 64, "lo_had": True},
]


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-030: Low-Bit + Hadamard + Mixed-Precision + Non-Uniform Specialist MoE Packs")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--reap-npz", type=str, default="runs/exp028_modular_moe/reap_5domain_qwen3_30b.npz")
    parser.add_argument("--math-cache-dir", type=str, default="runs/exp024_moe_strip_cartridges")
    parser.add_argument("--out-dir", type=str, default="runs/exp030_lowbit_mixed_precision")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arm names to run")
    parser.add_argument("--resume", action="store_true", help="Skip arms already saved in summary JSON")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "exp030_summary.json"

    t_global = time.perf_counter()
    print(f"[EXP-030] Loading Qwen3-30B-A3B from {args.model_path} ...", flush=True)
    model, tokenizer = mlx_load(args.model_path)
    orig_mlps = [layer.mlp for layer in model.model.layers]
    orig_gb = round(model_weight_nbytes(model) / 1e9, 3)
    print(f"[EXP-030] Loaded model ({len(orig_mlps)} layers, {orig_gb:.3f} GB)", flush=True)

    # Load saved EXP-028 REAP scores (`eff_*` and `freq_*`)
    reap_npz = np.load(args.reap_npz)
    eff_by_dom = {d: reap_npz[f"eff_{d}"] for d in EVAL_DOMAINS}
    freq_by_dom = {d: reap_npz[f"freq_{d}"] for d in EVAL_DOMAINS}

    # Build deterministic orthogonal randomized Hadamard matrices (shared across all 48 layers!)
    h_in_np = build_orthogonal_hadamard(2048, seed=302048)
    h_mid_np = build_orthogonal_hadamard(768, seed=300768)
    h_in_f32 = mx.array(h_in_np, dtype=mx.float32)
    h_mid_f32 = mx.array(h_mid_np, dtype=mx.float32)
    h_in_bf16 = h_in_f32.astype(mx.bfloat16)
    h_mid_bf16 = h_mid_f32.astype(mx.bfloat16)
    mx.eval(h_in_f32, h_mid_f32, h_in_bf16, h_mid_bf16)

    # Load benchmarks (identical to EXP-028!)
    _, gsm_test, math_test = load_math_benchmarks_from_json(
        args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=40, math_limit=40
    )
    code_bench_40 = build_extended_python_coding_bench_40()
    _, facts_core_60, facts_lt_60, _ = build_extended_world_knowledge_suite()
    prose_eval_40 = build_heldout_prose_eval_40()

    # Load existing summary if resuming
    summary: dict[str, Any] = {}
    if args.resume and summary_path.exists():
        summary = json.loads(summary_path.read_text())
    summary.setdefault("model_orig_gb", orig_gb)
    summary.setdefault("model_bf16_gb", 61.064)
    summary.setdefault("arms", {})

    # Run Metal parity self-check first
    if "metal_parity" not in summary:
        kept_sample = select_ordered_kept_experts(eff_by_dom["math"], 48)
        summary["metal_parity"] = verify_metal_parity(
            model, orig_mlps, tokenizer, kept_sample, h_in_f32, h_mid_f32, h_in_bf16, h_mid_bf16
        )
        summary_path.write_text(json.dumps(summary, indent=2))

    # Filter arm list if requested
    selected_names = set(x.strip() for x in args.arms.split(",") if x.strip()) if args.arms else None
    arms_to_run = [a for a in ARM_SPECS if (selected_names is None or a["name"] in selected_names)]

    for arm in arms_to_run:
        name = arm["name"]
        if args.resume and name in summary["arms"] and all(k in summary["arms"][name] for k in ("gsm8k_acc", "code_40_pass1", "facts_120_acc", "prose_ppl")):
            print(f"[SKIP] {name} already complete in summary", flush=True)
            continue

        t_arm = time.perf_counter()
        print(f"\n==================== ARM: {name} ====================", flush=True)
        arm_res: dict[str, Any] = {"spec": arm}
        mode = arm["mode"]

        if mode == "full":
            kept_full = [np.arange(128, dtype=np.int32) for _ in range(len(orig_mlps))]
            if arm["hi_bits"] == 4 and arm["hi_g"] == 64 and not arm["hi_had"]:
                install_mlps(model, orig_mlps)
                arm_gb = round(model_weight_nbytes(model) / 1e9, 3)
                build_sec = 0.0
            else:
                t0 = time.perf_counter()
                blks = build_arm_moe_layers(
                    orig_mlps, kept_full,
                    k_hi=None, hi_bits=arm["hi_bits"], hi_group_size=arm["hi_g"], hi_hadamard=arm["hi_had"],
                    h_in_f32=h_in_f32, h_mid_f32=h_mid_f32, h_in_bf16=h_in_bf16, h_mid_bf16=h_mid_bf16,
                )
                install_mlps(model, blks)
                arm_gb = round(model_weight_nbytes(model) / 1e9, 3)
                build_sec = round(time.perf_counter() - t0, 2)
                del blks

            arm_res["actual_gb"] = arm_gb
            arm_res["ratio_vs_bf16"] = round(61.064 / max(arm_gb, 1e-6), 2)
            arm_res["build_sec"] = build_sec
            for dom in EVAL_DOMAINS:
                m = eval_single_domain(
                    model, tokenizer, dom, gsm_test, math_test, code_bench_40,
                    facts_core_60, facts_lt_60, prose_eval_40, batch_size=args.batch_size,
                )
                arm_res.update(m)
                print(f"  [{name} | {arm_gb:.2f} GB | {dom}] {m}", flush=True)
            install_mlps(model, orig_mlps)
            mx.clear_cache()
            gc.collect()
        else:
            # Per-domain specialist pack!
            gb_list: list[float] = []
            build_secs: list[float] = []
            budget_stats_by_dom: dict[str, Any] = {}
            for dom in EVAL_DOMAINS:
                if mode == "spec_uniform":
                    kept_dom = select_ordered_kept_experts(eff_by_dom[dom], arm["k"])
                elif mode == "spec_nonuniform":
                    budgets = allocate_nonuniform_layer_budgets(
                        freq_by_dom[dom], mean_k=arm["k"], min_k=arm["min_k"], max_k=arm["max_k"]
                    )
                    budget_stats_by_dom[dom] = summarize_layer_budget_stats(budgets)
                    kept_dom = select_ordered_kept_experts(eff_by_dom[dom], budgets)
                else:
                    raise ValueError(f"Unknown arm mode {mode}")

                t0 = time.perf_counter()
                blks = build_arm_moe_layers(
                    orig_mlps, kept_dom,
                    k_hi=arm["k_hi"],
                    hi_bits=arm["hi_bits"], hi_group_size=arm["hi_g"], hi_hadamard=arm["hi_had"],
                    lo_bits=arm.get("lo_bits", 2), lo_group_size=arm.get("lo_g", 32), lo_hadamard=arm.get("lo_had", True),
                    h_in_f32=h_in_f32, h_mid_f32=h_mid_f32, h_in_bf16=h_in_bf16, h_mid_bf16=h_mid_bf16,
                )
                install_mlps(model, blks)
                arm_gb = round(model_weight_nbytes(model) / 1e9, 3)
                build_secs.append(round(time.perf_counter() - t0, 2))
                gb_list.append(arm_gb)

                m = eval_single_domain(
                    model, tokenizer, dom, gsm_test, math_test, code_bench_40,
                    facts_core_60, facts_lt_60, prose_eval_40, batch_size=args.batch_size,
                )
                arm_res.update(m)
                print(f"  [{name} | {arm_gb:.2f} GB | {dom}] {m}", flush=True)

                # Free temporary pack tensors immediately before next domain!
                install_mlps(model, orig_mlps)
                del blks
                mx.clear_cache()
                gc.collect()

            mean_gb = round(float(np.mean(gb_list)), 3)
            arm_res["actual_gb"] = mean_gb
            arm_res["ratio_vs_bf16"] = round(61.064 / max(mean_gb, 1e-6), 2)
            arm_res["mean_build_sec"] = round(float(np.mean(build_secs)), 2)
            if budget_stats_by_dom:
                arm_res["nonuniform_budgets"] = budget_stats_by_dom

        arm_res["wall_sec"] = round(time.perf_counter() - t_arm, 1)
        summary["arms"][name] = arm_res
        summary["total_wall_sec"] = round(time.perf_counter() - t_global, 1)
        summary_path.write_text(json.dumps(summary, indent=2))
        print(
            f"[DONE {name}] {arm_res['actual_gb']:.2f} GB ({arm_res['ratio_vs_bf16']}x vs BF16) | "
            f"GSM8K={arm_res['gsm8k_acc']:.3f} MATH500={arm_res['math500_acc']:.3f} "
            f"Code40={arm_res['code_40_pass1']:.3f} Facts120={arm_res['facts_120_acc']:.3f} "
            f"ProsePPL={arm_res['prose_ppl']:.2f} ({arm_res['wall_sec']}s)",
            flush=True,
        )

    print(f"\n[EXP-030 COMPLETE] Saved {summary_path} in {summary['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
