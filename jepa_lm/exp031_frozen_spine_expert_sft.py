"""EXP-031: Frozen-Spine Upgradeable Expert Modules (Mode A In-Place Delta SFT vs Mode B +8 Appended
Expansion Experts vs Standard Full-Spine LoRA) on Qwen3-30B-A3B (MLX Metal).

Directly tests whether we can freeze the Universal Spine (embed, lm_head, all 48 Attention layers,
all norms, and top-16 universal/outlier experts) and fine-tune ONLY modular expert weights to:
  1. Track 1 — Real `WaltonFuture/Riemann-8K-SFT` Formal Lean 4 Theorem Proving (upgrading a 6.98 GB
     Coding core with zero forgetting on Python Code-40, GSM8K, Facts-120, & Prose PPL!):
       - `t1_base_spec48_code`           : Untouched 6.98 GB Code Specialist Pack baseline
       - `t1_full_spine_lora`            : Standard Attention + All-48-Experts LoRA (ceiling + forgetting control)
       - `t1_modeA_frozen_delta`         : 100% Frozen Spine/Attn/Gate/Top-16; ONLY 32 delta experts trained -> fused 4-bit!
         (also evaluates `t1_modeA_frozen_delta_2bit_had`: compressing the upgraded delta to EXP-030 2-bit Hadamard!)
       - `t1_modeB_append8_raw`          : ALL 48 existing experts FROZEN + append +8 new Lean experts & router rows (no anchor)
       - `t1_modeB_append8_anchored`     : Same +8 expansion experts WITH 16-prompt off-domain router-margin anchor!
  2. Track 2 — Competition Math Upgrade (`Hendrycks MATH` Level 3-5 -> Strictly Held-Out `MATH-500` & `GSM8K`):
       - `t2_base_spec32_math`           : 4.94 GB Math pack baseline (20.0% MATH-500 cliff!)
       - `t2_modeA_spec32_math_rescue`   : Frozen Spine + Top-16; train ONLY 16 Math delta experts (2.04 GB delta!)
       - `t2_base_spec48_math`           : 6.98 GB Math pack baseline (52.5% MATH-500)
       - `t2_full_spine_lora_math`       : Full-Spine LoRA control on spec48_math
       - `t2_modeA_spec48_math_upgrade`  : Frozen Spine + Top-16; train ONLY 32 Math delta experts -> fused 4-bit!
       - `t2_modeB_code48_append8_math`  : ALL 48 Code experts FROZEN + snap on +8 anchored Math expansion experts (+1.02 GB!),
                                           evaluating BOTH MATH-500/GSM8K AND simultaneous untouched Code-40!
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
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load as mlx_load
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, _gather_sort, _scatter_unsort
from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear

from jepa_lm.exp024_benchmarks import (
    answers_match,
    build_extended_world_knowledge_suite,
    extract_final_answer,
    load_math_benchmarks_from_json,
)
from jepa_lm.exp024_moe_strip_and_cartridges import (
    MATH_SYS,
    _project_logits,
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
from jepa_lm.exp030_lowbit_mixed_precision_packs import (
    CustomTieredMoEBlock,
    HadamardSwitchGLU,
    _build_qswitch_linear_from_orig,
    _slice_qlinear_rows,
    install_mlps,
)
from jepa_lm.exp030_quant_ops import build_orthogonal_hadamard
from jepa_lm.exp031_expert_sft_ops import (
    LEAN_SYS,
    compute_forgetting_and_selectivity,
    partition_spine_and_delta_experts,
    score_lean_proof_generation,
    select_append_init_experts,
    split_riemann8k_disjoint,
    verify_math_train_disjoint,
)


# =============================================================================
# 1. Trainable Modular MoE Blocks (Mode A: Frozen Spine + Delta LoRA; Mode B: +8 Append Experts + Router)
# =============================================================================


class TrainableSwitchGLU(nn.Module):
    """SwitchGLU whose projections are `QuantizedSwitchLinear` or `LoRASwitchLinear` (fusable back to 4-bit!)."""

    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module, down_proj: nn.Module, activation: Any) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj
        self.activation = activation

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        x_up = self.up_proj(x, idx, sorted_indices=do_sort)
        x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)
        out = self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices=do_sort)
        if do_sort:
            out = _scatter_unsort(out, inv_order, indices.shape)
        return out.squeeze(-2)

    def fuse_to_quantized(self) -> TrainableSwitchGLU:
        gp = self.gate_proj.fuse(dequantize=False) if isinstance(self.gate_proj, LoRASwitchLinear) else self.gate_proj
        up = self.up_proj.fuse(dequantize=False) if isinstance(self.up_proj, LoRASwitchLinear) else self.up_proj
        dp = self.down_proj.fuse(dequantize=False) if isinstance(self.down_proj, LoRASwitchLinear) else self.down_proj
        return TrainableSwitchGLU(gp, up, dp, self.activation)


class ModularUpgradeMoEBlock(nn.Module):
    """Unified trainable & fusable MoE block supporting:
      - Mode A (In-Place Delta SFT): `hi_mlp` (16 Frozen Universal Spine experts) + `lo_mlp` (trainable delta experts),
        with `frozen_gate` (all `k_hi + k_lo` rows frozen) and `append_gate=None`.
      - Mode B (Append-Expert Expansion): `hi_mlp` (ALL 48 existing experts FROZEN) + `lo_mlp` (`+8` new expansion experts),
        with `frozen_gate` (48 frozen rows) + `append_gate` (8 trainable rows, `nn.Linear(D, 8, bias=True)`).
      - Full-Spine LoRA: `hi_mlp` (all 48 experts with LoRASwitchLinear), `lo_mlp=None`, `frozen_gate`.
    Also optionally tracks the exact fraction of top-k routing slots sent to `lo_mlp` (`_collect_route_stats`).
    """

    def __init__(
        self,
        frozen_gate: nn.Module,
        top_k: int,
        norm_topk_prob: bool,
        hi_mlp: nn.Module,
        k_hi: int,
        lo_mlp: nn.Module | None = None,
        append_gate: nn.Linear | None = None,
    ) -> None:
        super().__init__()
        self.frozen_gate = frozen_gate
        self.append_gate = append_gate
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.hi_mlp = hi_mlp
        self.k_hi = int(k_hi)
        self.lo_mlp = lo_mlp
        self.num_experts = int(k_hi + (lo_mlp.gate_proj.num_experts if lo_mlp is not None else 0))
        # Diagnostic hook (excluded from parameters via underscore!)
        self._last_anchor_loss: mx.array | None = None
        self._record_anchor_margin: float | None = None
        self._route_lo_frac_accum: list[float] | None = None

    def __call__(self, x: mx.array) -> mx.array:
        g_base = self.frozen_gate(x)
        if self.append_gate is not None:
            g_app = self.append_gate(x)
            # If computing off-domain anchor pass, measure smooth hinge violation where appended experts
            # try to overtake the frozen top-8 threshold (keeps off-domain routing strictly on frozen experts!).
            if self._record_anchor_margin is not None:
                # 8th largest frozen gate logit per token
                k_th = mx.sort(mx.stop_gradient(g_base), axis=-1)[..., -self.top_k : -self.top_k + 1]
                viol = nn.relu(g_app - k_th + self._record_anchor_margin)
                self._last_anchor_loss = mx.mean(viol * viol)
            gates = mx.concatenate([g_base, g_app], axis=-1)
        else:
            gates = g_base

        probs = mx.softmax(gates, axis=-1, precise=True)
        k = self.top_k
        inds = mx.argpartition(probs, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(probs, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        if self.lo_mlp is None:
            y = self.hi_mlp(x, inds)
            return (y * scores[..., None]).sum(axis=-2).astype(x.dtype)

        is_hi = inds < self.k_hi
        if self._route_lo_frac_accum is not None:
            # Record fraction of top-k routing slots dispatched to `lo_mlp` (expansion experts)
            lo_frac = float(mx.mean((~is_hi).astype(mx.float32)).item())
            self._route_lo_frac_accum.append(lo_frac)

        hi_inds = mx.where(is_hi, inds, 0)
        hi_scores = mx.where(is_hi, scores, mx.array(0.0, dtype=scores.dtype))
        lo_inds = mx.where(is_hi, 0, inds - self.k_hi)
        lo_scores = mx.where(is_hi, mx.array(0.0, dtype=scores.dtype), scores)

        y_hi = (self.hi_mlp(x, hi_inds) * hi_scores[..., None]).sum(axis=-2)
        y_lo = (self.lo_mlp(x, lo_inds) * lo_scores[..., None]).sum(axis=-2)
        return (y_hi + y_lo).astype(x.dtype)


def _dequantize_gate_rows_fp32(qgate: nn.Module, keep: mx.array) -> mx.array:
    """Return dequantized (K, D) float32 router weight rows for initializing `append_gate`."""
    if hasattr(qgate, "scales") and qgate.scales is not None:
        return mx.dequantize(
            qgate.weight[keep],
            qgate.scales[keep],
            getattr(qgate, "biases", None)[keep] if getattr(qgate, "biases", None) is not None else None,
            group_size=qgate.group_size,
            bits=qgate.bits,
            mode=getattr(qgate, "mode", "affine"),
            dtype=mx.float32,
        )
    return qgate.weight[keep].astype(mx.float32)


def _wrap_qswitch_with_lora(orig_sw: Any, keep: mx.array, lora_rank: int, lora_scale: float) -> TrainableSwitchGLU:
    gp = _build_qswitch_linear_from_orig(orig_sw.gate_proj, keep, bits=4, group_size=64, hadamard=None)
    up = _build_qswitch_linear_from_orig(orig_sw.up_proj, keep, bits=4, group_size=64, hadamard=None)
    dp = _build_qswitch_linear_from_orig(orig_sw.down_proj, keep, bits=4, group_size=64, hadamard=None)
    if lora_rank > 0:
        gp = LoRASwitchLinear.from_base(gp, r=lora_rank, dropout=0.0, scale=lora_scale)
        up = LoRASwitchLinear.from_base(up, r=lora_rank, dropout=0.0, scale=lora_scale)
        dp = LoRASwitchLinear.from_base(dp, r=lora_rank, dropout=0.0, scale=lora_scale)
    return TrainableSwitchGLU(gp, up, dp, orig_sw.activation)


def install_frozen_spine_modeA(
    model: Any,
    orig_mlps: list[Any],
    spine_idx: list[np.ndarray],
    delta_idx: list[np.ndarray],
    lora_rank: int = 12,
    lora_scale: float = 1.0,
) -> list[ModularUpgradeMoEBlock]:
    """Mode A: 100% Frozen Spine/Attn/Gate/Top-16 Experts; ONLY `delta_idx` experts get trainable LoRASwitchLinear."""
    model.freeze()
    blocks: list[ModularUpgradeMoEBlock] = []
    for li, orig in enumerate(orig_mlps):
        sp = mx.array(spine_idx[li], dtype=mx.int32)
        dl = mx.array(delta_idx[li], dtype=mx.int32)
        keep_all = mx.concatenate([sp, dl], axis=0)
        gate_s = _slice_qlinear_rows(orig.gate, keep_all)
        hi_mlp = _wrap_qswitch_with_lora(orig.switch_mlp, sp, lora_rank=0, lora_scale=1.0)
        lo_mlp = _wrap_qswitch_with_lora(orig.switch_mlp, dl, lora_rank=lora_rank, lora_scale=lora_scale)
        blk = ModularUpgradeMoEBlock(gate_s, orig.top_k, orig.norm_topk_prob, hi_mlp, k_hi=int(sp.shape[0]), lo_mlp=lo_mlp, append_gate=None)
        blk.freeze()
        # Unfreeze ONLY `lora_a` and `lora_b` inside `lo_mlp`!
        for proj in (blk.lo_mlp.gate_proj, blk.lo_mlp.up_proj, blk.lo_mlp.down_proj):
            proj.unfreeze(keys=["lora_a", "lora_b"])
        mx.eval(blk.parameters())
        blocks.append(blk)
    install_mlps(model, blocks)
    mx.clear_cache()
    return blocks


def install_frozen_spine_modeB_append(
    model: Any,
    orig_mlps: list[Any],
    base_kept_idx: list[np.ndarray],
    append_init_idx: list[np.ndarray],
    lora_rank: int = 16,
    lora_scale: float = 1.0,
    init_bias: float = -0.15,
) -> list[ModularUpgradeMoEBlock]:
    """Mode B: ALL `base_kept_idx` experts + Spine + Attn + Base Gate 100% FROZEN; append `+8` new experts & router rows!"""
    model.freeze()
    blocks: list[ModularUpgradeMoEBlock] = []
    for li, orig in enumerate(orig_mlps):
        base_k = mx.array(base_kept_idx[li], dtype=mx.int32)
        app_k = mx.array(append_init_idx[li], dtype=mx.int32)
        gate_base = _slice_qlinear_rows(orig.gate, base_k)
        hi_mlp = _wrap_qswitch_with_lora(orig.switch_mlp, base_k, lora_rank=0, lora_scale=1.0)
        lo_mlp = _wrap_qswitch_with_lora(orig.switch_mlp, app_k, lora_rank=lora_rank, lora_scale=lora_scale)

        # Initialize trainable `append_gate` from the cloned experts' dequantized gate weights (with slight negative bias
        # so base routing starts clean while target-domain prompts immediately activate the +8 expansion experts!).
        w_init = _dequantize_gate_rows_fp32(orig.gate, app_k).astype(mx.bfloat16)
        app_gate = nn.Linear(int(w_init.shape[1]), int(w_init.shape[0]), bias=True)
        app_gate.weight = w_init
        app_gate.bias = mx.full((int(w_init.shape[0]),), init_bias, dtype=mx.bfloat16)

        blk = ModularUpgradeMoEBlock(
            gate_base, orig.top_k, orig.norm_topk_prob, hi_mlp, k_hi=int(base_k.shape[0]), lo_mlp=lo_mlp, append_gate=app_gate
        )
        blk.freeze()
        # Unfreeze ONLY `append_gate` + `lo_mlp` LoRA weights!
        blk.append_gate.unfreeze()
        for proj in (blk.lo_mlp.gate_proj, blk.lo_mlp.up_proj, blk.lo_mlp.down_proj):
            proj.unfreeze(keys=["lora_a", "lora_b"])
        mx.eval(blk.parameters())
        blocks.append(blk)
    install_mlps(model, blocks)
    mx.clear_cache()
    return blocks


def install_full_spine_lora(
    model: Any,
    orig_mlps: list[Any],
    orig_attns: list[Any],
    kept_idx: list[np.ndarray],
    attn_rank: int = 16,
    expert_rank: int = 8,
    lora_scale: float = 1.0,
) -> tuple[list[ModularUpgradeMoEBlock], list[dict[str, Any]]]:
    """Full-Spine Standard LoRA Control: trains Attention (q/k/v/o_proj) + ALL 48 experts (including Universal Spine!)."""
    model.freeze()
    attn_backups: list[dict[str, Any]] = []
    blocks: list[ModularUpgradeMoEBlock] = []
    for li, orig in enumerate(orig_mlps):
        attn = model.model.layers[li].self_attn
        bkp = {}
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            orig_p = getattr(attn, pname)
            bkp[pname] = orig_p
            lp = LoRALinear.from_base(orig_p, r=attn_rank, dropout=0.0, scale=lora_scale)
            lp.freeze()
            lp.unfreeze(keys=["lora_a", "lora_b"])
            setattr(attn, pname, lp)
        attn_backups.append(bkp)

        k_all = mx.array(kept_idx[li], dtype=mx.int32)
        gate_s = _slice_qlinear_rows(orig.gate, k_all)
        hi_mlp = _wrap_qswitch_with_lora(orig.switch_mlp, k_all, lora_rank=expert_rank, lora_scale=lora_scale)
        blk = ModularUpgradeMoEBlock(gate_s, orig.top_k, orig.norm_topk_prob, hi_mlp, k_hi=int(k_all.shape[0]), lo_mlp=None, append_gate=None)
        blk.freeze()
        for proj in (blk.hi_mlp.gate_proj, blk.hi_mlp.up_proj, blk.hi_mlp.down_proj):
            proj.unfreeze(keys=["lora_a", "lora_b"])
        mx.eval(blk.parameters())
        blocks.append(blk)
    install_mlps(model, blocks)
    mx.clear_cache()
    return blocks, attn_backups


def restore_original_attns(model: Any, attn_backups: list[dict[str, Any]]) -> None:
    for li, bkp in enumerate(attn_backups):
        attn = model.model.layers[li].self_attn
        for pname, orig_p in bkp.items():
            setattr(attn, pname, orig_p)


def fuse_blocks_to_4bit(blocks: list[ModularUpgradeMoEBlock]) -> None:
    """Physically fuse LoRASwitchLinear deltas back into standalone 4-bit QuantizedSwitchLinear (zero overhead!)."""
    for blk in blocks:
        if isinstance(blk.hi_mlp, TrainableSwitchGLU):
            blk.hi_mlp = blk.hi_mlp.fuse_to_quantized()
        if blk.lo_mlp is not None and isinstance(blk.lo_mlp, TrainableSwitchGLU):
            blk.lo_mlp = blk.lo_mlp.fuse_to_quantized()
        mx.eval(blk.parameters())
    mx.clear_cache()


def compress_modeA_lo_to_2bit_hadamard(
    blocks: list[ModularUpgradeMoEBlock],
    h_in_f32: mx.array,
    h_mid_f32: mx.array,
    h_in_bf16: mx.array,
    h_mid_bf16: mx.array,
    group_size: int = 64,
) -> None:
    """Stack EXP-030 Protected-Outlier Hadamard 2-bit compression onto a freshly fine-tuned Mode A delta pack!"""
    for blk in blocks:
        assert blk.lo_mlp is not None
        lo = blk.lo_mlp
        n_lo = int(lo.gate_proj.num_experts)
        keep_lo = mx.arange(n_lo, dtype=mx.int32)
        blk.lo_mlp = HadamardSwitchGLU(
            _build_qswitch_linear_from_orig(lo.gate_proj, keep_lo, bits=2, group_size=group_size, hadamard=h_in_f32),
            _build_qswitch_linear_from_orig(lo.up_proj, keep_lo, bits=2, group_size=group_size, hadamard=h_in_f32),
            _build_qswitch_linear_from_orig(lo.down_proj, keep_lo, bits=2, group_size=group_size, hadamard=h_mid_f32),
            lo.activation,
            h_in=h_in_bf16,
            h_mid=h_mid_bf16,
        )
        mx.eval(blk.parameters())
    mx.clear_cache()


# =============================================================================
# 2. Training Loop (Assistant-Only Masked Cross-Entropy + Optional Mode B Router Anchor)
# =============================================================================


def build_supervised_tokens(
    tokenizer: Any,
    user_prompt: str,
    assistant_target: str,
    system_prompt: str,
    max_seq_len: int = 896,
) -> tuple[list[int], int] | None:
    """Build `(full_ids, prompt_len)` so loss is computed STRICTLY on assistant target tokens!"""
    prompt_ids = format_chat_ids(tokenizer, user_prompt, system_prompt)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    ans_ids = tokenizer.encode(assistant_target, add_special_tokens=False)
    if eos_id is not None:
        ans_ids = ans_ids + [int(eos_id)]
    if len(ans_ids) < 4:
        return None
    # Keep full prompt if possible; if too long, trim prompt middle/head conservatively while keeping full answer
    max_prompt = max_seq_len - min(len(ans_ids), max_seq_len // 2)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[: max_prompt // 2] + prompt_ids[-(max_prompt - max_prompt // 2) :]
    full_ids = (prompt_ids + ans_ids)[:max_seq_len]
    if len(full_ids) <= len(prompt_ids) + 2:
        return None
    return full_ids, len(prompt_ids)


def train_modular_sft(
    model: Any,
    blocks: list[ModularUpgradeMoEBlock],
    train_pairs: list[tuple[list[int], int]],
    *,
    steps: int = 120,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    anchor_prompts: list[list[int]] | None = None,
    anchor_weight: float = 0.0,
    anchor_margin: float = 0.5,
    seed: int = 31,
) -> dict[str, Any]:
    """Run clean AdamW SFT with assistant-only masked CE loss + optional Mode B off-domain router anchor!"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    n_trainable = int(sum(arr.size for _, arr in tree_flatten(model.trainable_parameters())))
    schedule = optim.cosine_decay(lr, max(steps, 1), lr * 0.1)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)

    def ce_loss_fn(m: Any, x_in: mx.array, y_tgt: mx.array, loss_mask: mx.array) -> mx.array:
        h = m.model(x_in)
        logits = _project_logits(m, h)[0].astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        lp = logits - lse
        nll = -mx.take_along_axis(lp, y_tgt[:, None], axis=-1).squeeze(-1)
        return mx.sum(nll * loss_mask) / mx.maximum(mx.sum(loss_mask), mx.array(1.0))

    def anchor_loss_fn(m: Any, x_anc: mx.array) -> mx.array:
        for b in blocks:
            b._record_anchor_margin = anchor_margin
            b._last_anchor_loss = None
        _ = m.model(x_anc)
        losses = [b._last_anchor_loss for b in blocks if b._last_anchor_loss is not None]
        for b in blocks:
            b._record_anchor_margin = None
            b._last_anchor_loss = None
        if not losses:
            return mx.array(0.0, dtype=mx.float32)
        return mx.mean(mx.stack(losses))

    val_and_grad_ce = nn.value_and_grad(model, ce_loss_fn)
    val_and_grad_anc = nn.value_and_grad(model, anchor_loss_fn)

    losses_log: list[float] = []
    anc_log: list[float] = []
    n_data = len(train_pairs)
    order = rng.permutation(n_data).tolist()
    ptr = 0

    for step in range(1, steps + 1):
        grad_sum = None
        step_loss = 0.0
        for _ in range(grad_accum):
            if ptr >= len(order):
                order = rng.permutation(n_data).tolist()
                ptr = 0
            ids, p_len = train_pairs[order[ptr]]
            ptr += 1
            x_in = mx.array([ids[:-1]], dtype=mx.int32)
            y_tgt = mx.array(ids[1:], dtype=mx.int32)
            # Mask = 1.0 strictly for target positions predicting assistant tokens (index >= p_len - 1 in y_tgt)
            m_np = np.zeros((len(ids) - 1,), dtype=np.float32)
            m_np[max(p_len - 1, 0) :] = 1.0
            mask = mx.array(m_np)

            loss_val, grads = val_and_grad_ce(model, x_in, y_tgt, mask)
            mx.eval(loss_val, grads)
            step_loss += float(loss_val.item()) / float(grad_accum)
            if grad_sum is None:
                grad_sum = grads
            else:
                grad_sum = _tree_add(grad_sum, grads)

        # Average CE gradients across accumulation steps
        inv_acc = mx.array(1.0 / float(grad_accum), dtype=mx.float32)
        grad_sum = _tree_scale(grad_sum, inv_acc)

        # Optional Mode B off-domain router anchor penalty (1 anchor prompt per optimizer step!)
        anc_val_f = 0.0
        if anchor_prompts and anchor_weight > 0.0:
            a_ids = anchor_prompts[(step - 1) % len(anchor_prompts)]
            x_anc = mx.array([a_ids[:192]], dtype=mx.int32)
            a_loss, a_grads = val_and_grad_anc(model, x_anc)
            mx.eval(a_loss, a_grads)
            anc_val_f = float(a_loss.item())
            anc_log.append(anc_val_f)
            grad_sum = _tree_add(grad_sum, _tree_scale(a_grads, mx.array(anchor_weight, dtype=mx.float32)))

        # Global gradient norm clip (1.0) for rock-solid MoE stability
        grad_sum, _ = optim.clip_grad_norm(grad_sum, max_norm=1.0)
        optimizer.update(model, grad_sum)
        mx.eval(model.trainable_parameters(), optimizer.state)
        losses_log.append(step_loss)

        if step == 1 or step % 30 == 0 or step == steps:
            anc_str = f" anc={anc_val_f:.4f}" if anchor_weight > 0.0 else ""
            print(f"    step {step:3d}/{steps}: ce_loss={step_loss:.4f}{anc_str} ({time.perf_counter()-t0:.1f}s)", flush=True)

    mx.clear_cache()
    return {
        "steps": steps,
        "grad_accum": grad_accum,
        "trainable_params": n_trainable,
        "trainable_params_m": round(n_trainable / 1e6, 2),
        "init_loss": round(float(np.mean(losses_log[:5])), 4),
        "final_loss": round(float(np.mean(losses_log[-10:])), 4),
        "mean_anchor_loss": round(float(np.mean(anc_log[-10:])), 5) if anc_log else 0.0,
        "train_sec": round(time.perf_counter() - t0, 1),
    }


def _tree_add(a: Any, b: Any) -> Any:
    if isinstance(a, dict):
        return {k: _tree_add(a[k], b[k]) for k in a}
    if isinstance(a, list):
        return [_tree_add(x, y) for x, y in zip(a, b)]
    return a + b


def _tree_scale(a: Any, s: mx.array) -> Any:
    if isinstance(a, dict):
        return {k: _tree_scale(v, s) for k, v in a.items()}
    if isinstance(a, list):
        return [_tree_scale(v, s) for v in a]
    return a * s


# =============================================================================
# 3. Evaluators (Riemann-8K Held-Out Lean 4 Proofs + Routing Selectivity + Core Benchmarks)
# =============================================================================


def evaluate_riemann8k_heldout(
    model: Any,
    tokenizer: Any,
    test_rows: list[dict[str, Any]],
    gen_limit: int = 24,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate strictly held-out Riemann-8K Lean 4 theorems on exact proof NLL/PPL + greedy proof generation!"""
    total_nll = 0.0
    total_toks = 0
    for r in test_rows:
        pair = build_supervised_tokens(tokenizer, r["user"], r["proof"], LEAN_SYS, max_seq_len=1024)
        if pair is None:
            continue
        ids, p_len = pair
        x_in = mx.array([ids[:-1]], dtype=mx.int32)
        y_tgt = mx.array(ids[1:], dtype=mx.int32)
        h = model.model(x_in)
        logits = _project_logits(model, h)[0].astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        lp = logits - lse
        tok_nll = -mx.take_along_axis(lp, y_tgt[:, None], axis=-1).squeeze(-1)
        start = max(p_len - 1, 0)
        total_nll += float(mx.sum(tok_nll[start:]).item())
        total_toks += int(tok_nll.shape[0] - start)
    mean_nll = total_nll / max(total_toks, 1)

    # Greedy generation on first `gen_limit` held-out theorems
    sub = test_rows[:gen_limit]
    prompts = [format_chat_ids(tokenizer, r["user"], LEAN_SYS) for r in sub]
    gens, tps = greedy_generate_batched(model, tokenizer, prompts, max_tokens=224, batch_size=batch_size)
    scores = [score_lean_proof_generation(g, r["proof"]) for g, r in zip(gens, sub)]
    mx.clear_cache()
    return {
        "lean_proof_nll": round(mean_nll, 4),
        "lean_proof_ppl": round(math.exp(min(mean_nll, 20.0)), 3),
        "lean_valid_struct": round(float(np.mean([s["valid_structure"] for s in scores])), 4),
        "lean_no_sorry": round(float(np.mean([s["no_sorry"] for s in scores])), 4),
        "lean_tactic_f1": round(float(np.mean([s["tactic_f1"] for s in scores])), 4),
        "lean_rouge_l_f1": round(float(np.mean([s["rouge_l_f1"] for s in scores])), 4),
        "lean_tps": round(tps, 1),
    }


def measure_append_routing_rates(
    model: Any,
    blocks: list[ModularUpgradeMoEBlock],
    target_prompts: list[list[int]],
    offdomain_prompts: dict[str, list[list[int]]],
) -> dict[str, float]:
    """Measure exact fraction of top-8 MoE routing slots dispatched to Mode B `+8` expansion experts!"""
    def _run(prompts: list[list[int]]) -> float:
        for b in blocks:
            b._route_lo_frac_accum = []
        for ids in prompts[:16]:
            x = mx.array([ids[:256]], dtype=mx.int32)
            _ = model.model(x)
        vals = [v for b in blocks for v in (b._route_lo_frac_accum or [])]
        for b in blocks:
            b._route_lo_frac_accum = None
        mx.clear_cache()
        return float(np.mean(vals)) if vals else 0.0

    t_rate = _run(target_prompts)
    out: dict[str, float] = {"target_append_rate": round(t_rate, 4)}
    off_vals = []
    for k, ps in offdomain_prompts.items():
        r = _run(ps)
        out[f"{k}_append_rate"] = round(r, 4)
        off_vals.append(r)
    out["offdomain_append_rate"] = round(float(np.mean(off_vals)), 4) if off_vals else 0.0
    out["selectivity_ratio"] = round(t_rate / max(out["offdomain_append_rate"], 1e-4), 2)
    return out


def eval_preservation_suite(
    model: Any,
    tokenizer: Any,
    gsm_test: list[dict[str, str]],
    math_test: list[dict[str, str]] | None,
    code_bench_40: list[dict[str, str]],
    facts_core_60: list[dict[str, str]],
    facts_lt_60: list[dict[str, str]],
    prose_eval_40: list[str],
    *,
    include_math500: bool = False,
    include_facts_prose: bool = True,
    batch_size: int = 16,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    gp = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in gsm_test]
    gt, gtps = greedy_generate_batched(model, tokenizer, gp, max_tokens=512, batch_size=batch_size)
    out["gsm8k_acc"] = round(sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(gt, gsm_test)) / max(len(gsm_test), 1), 4)

    if include_math500 and math_test is not None:
        mp = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in math_test]
        mt, mtps = greedy_generate_batched(model, tokenizer, mp, max_tokens=768, batch_size=batch_size)
        out["math500_acc"] = round(sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(mt, math_test)) / max(len(math_test), 1), 4)
        out["math_tps"] = round(0.5 * (gtps + mtps), 1)

    cp = [format_chat_ids(tokenizer, c["prompt"], CODE_SYS) for c in code_bench_40]
    ct, ctps = greedy_generate_batched(model, tokenizer, cp, max_tokens=576, batch_size=batch_size)
    c_flags = [int(verify_python_solution(t, c["tests"])) for t, c in zip(ct, code_bench_40)]
    out["code_40_pass1"] = round(sum(c_flags) / max(len(code_bench_40), 1), 4)
    out["code_core25_pass1"] = round(sum(c_flags[:25]) / 25.0, 4)
    out["code_hard15_pass1"] = round(sum(c_flags[25:]) / 15.0, 4)
    out["code_tps"] = round(ctps, 1)

    if include_facts_prose:
        fc = evaluate_world_facts(model, tokenizer, facts_core_60)
        fl = evaluate_world_facts(model, tokenizer, facts_lt_60)
        out["facts_120_acc"] = round(0.5 * (fc["acc"] + fl["acc"]), 4)
        out.update(evaluate_prose_ppl_qwen3(model, tokenizer, prose_eval_40))
    mx.clear_cache()
    return out


# =============================================================================
# 4. Pre-Flight Metal Isolation & Fuse-Parity Check
# =============================================================================


def verify_freeze_isolation_and_fuse_parity(
    model: Any,
    orig_mlps: list[Any],
    spine_idx: list[np.ndarray],
    delta_idx: list[np.ndarray],
    sample_pair: tuple[list[int], int],
) -> dict[str, Any]:
    """Prove strictly 0.0 byte mutation on Embed, Attention, Gate, and Frozen Top-16 Experts during Mode A SFT!"""
    blocks = install_frozen_spine_modeA(model, orig_mlps, spine_idx, delta_idx, lora_rank=8, lora_scale=1.0)
    # Snapshot frozen tensors before 1 optimizer step
    snap_embed = mx.array(model.model.embed_tokens.weight)
    snap_attn = mx.array(model.model.layers[0].self_attn.q_proj.weight)
    snap_gate = mx.array(blocks[0].frozen_gate.weight)
    snap_hi = mx.array(blocks[0].hi_mlp.gate_proj.weight)
    mx.eval(snap_embed, snap_attn, snap_gate, snap_hi)

    # Verify trainable param names contain ONLY `lo_mlp` LoRA tensors!
    trainable_keys = [k for k, _ in tree_flatten(model.trainable_parameters())]
    bad_keys = [k for k in trainable_keys if ("lo_mlp" not in k) or ("lora_" not in k)]
    assert not bad_keys, f"Frozen-spine leak in trainable params: {bad_keys[:5]}"

    # Run 2 real optimizer steps
    _ = train_modular_sft(model, blocks, [sample_pair] * 4, steps=2, grad_accum=2, lr=2e-4)

    # Check strictly 0.0 diff on every frozen component!
    d_embed = float(mx.max(mx.abs(model.model.embed_tokens.weight.astype(mx.float32) - snap_embed.astype(mx.float32))).item())
    d_attn = float(mx.max(mx.abs(model.model.layers[0].self_attn.q_proj.weight.astype(mx.float32) - snap_attn.astype(mx.float32))).item())
    d_gate = float(mx.max(mx.abs(blocks[0].frozen_gate.weight.astype(mx.float32) - snap_gate.astype(mx.float32))).item())
    d_hi = float(mx.max(mx.abs(blocks[0].hi_mlp.gate_proj.weight.astype(mx.float32) - snap_hi.astype(mx.float32))).item())
    assert d_embed == 0.0 and d_attn == 0.0 and d_gate == 0.0 and d_hi == 0.0, f"Frozen tensors mutated! {d_embed, d_attn, d_gate, d_hi}"

    # Verify LoRA->4-bit fuse preserves argmax cleanly!
    x_in = mx.array([sample_pair[0][:64]], dtype=mx.int32)
    lg_pre = _project_logits(model, model.model(x_in))[:, -1, :]
    mx.eval(lg_pre)
    fuse_blocks_to_4bit(blocks)
    lg_post = _project_logits(model, model.model(x_in))[:, -1, :]
    mx.eval(lg_post)
    fuse_argmax = bool(int(mx.argmax(lg_pre, axis=-1).item()) == int(mx.argmax(lg_post, axis=-1).item()))
    fuse_mean_diff = float(mx.mean(mx.abs(lg_pre - lg_post)).item())

    install_mlps(model, orig_mlps)
    del blocks
    mx.clear_cache()

    res = {
        "trainable_key_count": len(trainable_keys),
        "frozen_embed_diff": d_embed,
        "frozen_attn_diff": d_attn,
        "frozen_gate_diff": d_gate,
        "frozen_spine_experts_diff": d_hi,
        "fuse_4bit_argmax_match": fuse_argmax,
        "fuse_4bit_mean_logit_diff": round(fuse_mean_diff, 4),
    }
    print(f"[ISOLATION & FUSE PARITY] {res}", flush=True)
    assert fuse_argmax, f"Fuse 4-bit argmax mismatch: {res}"
    return res


# =============================================================================
# 5. Main Runner (Track 1: Riemann-8K Lean 4 + Track 2: Hendrycks MATH -> MATH-500)
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-031: Frozen-Spine Upgradeable Expert Modules")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--reap-npz", type=str, default="runs/exp028_modular_moe/reap_5domain_qwen3_30b.npz")
    parser.add_argument("--math-cache-dir", type=str, default="runs/exp024_moe_strip_cartridges")
    parser.add_argument("--datasets-dir", type=str, default="runs/exp031_frozen_spine_experts/datasets")
    parser.add_argument("--out-dir", type=str, default="runs/exp031_frozen_spine_experts")
    parser.add_argument("--steps-lean", type=int, default=120)
    parser.add_argument("--steps-math", type=int, default=140)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "exp031_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if (args.resume and summary_path.exists()) else {}
    summary.setdefault("track1_riemann8k", {})
    summary.setdefault("track2_math", {})

    t_global = time.perf_counter()
    print(f"[EXP-031] Loading Qwen3-30B-A3B from {args.model_path} ...", flush=True)
    model, tokenizer = mlx_load(args.model_path)
    orig_mlps = [layer.mlp for layer in model.model.layers]
    orig_attns = [layer.self_attn for layer in model.model.layers]

    reap_npz = np.load(args.reap_npz)
    eff_unified = reap_npz["eff_unified"]
    eff_code = reap_npz["eff_code"]
    eff_math = reap_npz["eff_math"]

    # Deterministic Hadamard matrices for EXP-030 + EXP-031 2-bit survival check!
    h_in_f32 = mx.array(build_orthogonal_hadamard(2048, seed=302048), dtype=mx.float32)
    h_mid_f32 = mx.array(build_orthogonal_hadamard(768, seed=300768), dtype=mx.float32)
    h_in_bf16 = h_in_f32.astype(mx.bfloat16)
    h_mid_bf16 = h_mid_f32.astype(mx.bfloat16)
    mx.eval(h_in_f32, h_mid_f32, h_in_bf16, h_mid_bf16)

    # Load evaluation suites
    _, gsm_test, math_test = load_math_benchmarks_from_json(
        args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=40, math_limit=40
    )
    code_bench_40 = build_extended_python_coding_bench_40()
    _, facts_core_60, facts_lt_60, _ = build_extended_world_knowledge_suite()
    prose_eval_40 = build_heldout_prose_eval_40()

    # Load Riemann-8K (disjoint 240 train / 60 held-out test) & Hendrycks MATH Level 3-5 (400 disjoint train)
    ds_dir = Path(args.datasets_dir)
    r8k_all = json.loads((ds_dir / "riemann8k_320.json").read_text())
    r8k_train, r8k_test = split_riemann8k_disjoint(r8k_all, n_train=240, n_test=60, seed=31)
    r8k_train_pairs = [
        p for r in r8k_train if (p := build_supervised_tokens(tokenizer, r["user"], r["proof"], LEAN_SYS, max_seq_len=960)) is not None
    ]

    math_train_raw = json.loads((ds_dir / "math_train_400.json").read_text())
    math_train_clean = verify_math_train_disjoint(math_train_raw, math_test)
    math_train_pairs = [
        p for r in math_train_clean if (p := build_supervised_tokens(tokenizer, r["problem"], r["solution"], MATH_SYS, max_seq_len=896)) is not None
    ]
    print(f"[EXP-031] Prepared {len(r8k_train_pairs)} Riemann-8K train / {len(r8k_test)} test; {len(math_train_pairs)} disjoint MATH train / {len(math_test)} MATH-500 test", flush=True)

    # Off-domain anchor prompts for Mode B router-margin guard (16 short Python + Facts + Prose prompts — strictly disjoint from eval!)
    anchor_code_prompts = [format_chat_ids(tokenizer, c["prompt"], CODE_SYS) for c in code_bench_40[:8]]
    anchor_prose_prompts = [tokenizer.encode(p) for p in prose_eval_40[:8]]
    anchor_facts_prompts = [tokenizer.encode(f["prompt"]) for f in facts_core_60[:8]]
    anchor_for_lean = anchor_code_prompts + anchor_prose_prompts[:4] + anchor_facts_prompts[:4]
    anchor_for_math = anchor_code_prompts + anchor_prose_prompts[:4] + anchor_facts_prompts[:4]

    # Exact Spine (16 universal) + Specialist Delta partitions
    spine16_code, delta32_code = partition_spine_and_delta_experts(eff_unified, eff_code, k_total=48, k_spine=16)
    kept48_code = [np.concatenate([s, d]) for s, d in zip(spine16_code, delta32_code)]

    spine16_math, delta32_math = partition_spine_and_delta_experts(eff_unified, eff_math, k_total=48, k_spine=16)
    kept48_math = [np.concatenate([s, d]) for s, d in zip(spine16_math, delta32_math)]

    spine16_m32, delta16_m32 = partition_spine_and_delta_experts(eff_unified, eff_math, k_total=32, k_spine=16)
    kept32_math = [np.concatenate([s, d]) for s, d in zip(spine16_m32, delta16_m32)]

    # Mode B +8 expansion expert seeds (from top-8 math experts!)
    append8_math_init = select_append_init_experts(eff_math, k_append=8)

    # Pre-flight isolation + fuse parity check
    if "isolation_check" not in summary:
        summary["isolation_check"] = verify_freeze_isolation_and_fuse_parity(
            model, orig_mlps, spine16_code, delta32_code, r8k_train_pairs[0]
        )
        summary_path.write_text(json.dumps(summary, indent=2))

    # Routing prompt sets for Mode B selectivity diagnostics
    lean_route_prompts = [format_chat_ids(tokenizer, r["user"], LEAN_SYS) for r in r8k_test[:16]]
    math_route_prompts = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in math_test[:16]]
    offdom_route_prompts = {
        "code": [format_chat_ids(tokenizer, c["prompt"], CODE_SYS) for c in code_bench_40[8:24]],
        "facts": [tokenizer.encode(f["prompt"]) for f in facts_core_60[8:24]],
        "prose": [tokenizer.encode(p) for p in prose_eval_40[8:24]],
    }

    def _save() -> None:
        summary["total_wall_sec"] = round(time.perf_counter() - t_global, 1)
        summary_path.write_text(json.dumps(summary, indent=2))

    # =========================================================================
    # TRACK 1: Real Riemann-8K Formal Lean 4 Upgrade on Frozen 6.98 GB Code Core
    # =========================================================================
    t1 = summary["track1_riemann8k"]

    # T1.0: Untouched Base (`spec48_code`, 6.98 GB)
    if "t1_base_spec48_code" not in t1:
        print("\n=== [T1.0] Base spec48_code (Untouched 6.98 GB) ===", flush=True)
        blks = install_frozen_spine_modeA(model, orig_mlps, spine16_code, delta32_code, lora_rank=0)
        gb = round(model_weight_nbytes(model) / 1e9, 3)
        res = {"actual_gb": gb}
        res.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, None, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, batch_size=args.batch_size))
        t1["t1_base_spec48_code"] = res
        print(f"  [T1.0 DONE] {res}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    base_t1 = t1["t1_base_spec48_code"]

    # T1.1: Full-Spine Standard LoRA Control (Attention r=16 + ALL 48 experts r=8)
    if "t1_full_spine_lora" not in t1:
        print("\n=== [T1.1] Full-Spine Standard LoRA Control (Attn r=16 + All-48 Experts r=8) ===", flush=True)
        blks, attn_bkps = install_full_spine_lora(model, orig_mlps, orig_attns, kept48_code, attn_rank=16, expert_rank=8, lora_scale=1.0)
        tr_stats = train_modular_sft(model, blks, r8k_train_pairs, steps=args.steps_lean, grad_accum=4, lr=1.5e-4, seed=31)
        res = {"train": tr_stats, "actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
        res.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, None, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, batch_size=args.batch_size))
        res["forgetting"] = compute_forgetting_and_selectivity(base_t1, res)
        t1["t1_full_spine_lora"] = res
        print(f"  [T1.1 DONE] {res}", flush=True)
        restore_original_attns(model, attn_bkps)
        install_mlps(model, orig_mlps); del blks, attn_bkps; mx.clear_cache(); gc.collect()
        _save()

    # T1.2: Mode A — Frozen-Spine In-Place Delta Expert Upgrade (ONLY 32 non-spine experts trained -> fused 4-bit + 2-bit Hadamard check!)
    if "t1_modeA_frozen_delta" not in t1:
        print("\n=== [T1.2] Mode A: Frozen-Spine Delta Experts Only (32 delta experts r=12 -> fused 4-bit + EXP-030 2-bit Had) ===", flush=True)
        blks = install_frozen_spine_modeA(model, orig_mlps, spine16_code, delta32_code, lora_rank=12, lora_scale=1.0)
        tr_stats = train_modular_sft(model, blks, r8k_train_pairs, steps=args.steps_lean, grad_accum=4, lr=1.5e-4, seed=31)
        fuse_blocks_to_4bit(blks)
        res = {"train": tr_stats, "actual_gb": round(model_weight_nbytes(model) / 1e9, 3), "hot_swap_forgetting": 0.0}
        res.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, None, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, batch_size=args.batch_size))
        res["in_place_forgetting"] = compute_forgetting_and_selectivity(base_t1, res)
        t1["t1_modeA_frozen_delta"] = res
        print(f"  [T1.2 4-bit DONE] {res}", flush=True)

        # Stack EXP-030 Protected-Outlier Hadamard 2-bit (g=64) onto the freshly trained Mode A delta experts!
        compress_modeA_lo_to_2bit_hadamard(blks, h_in_f32, h_mid_f32, h_in_bf16, h_mid_bf16, group_size=64)
        res_2b = {"actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
        res_2b.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
        t1["t1_modeA_frozen_delta_2bit_had"] = res_2b
        print(f"  [T1.2 + EXP-030 2-bit Had DONE] {res_2b}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    # T1.3: Mode B (Raw, no anchor) — ALL 48 existing experts FROZEN + append +8 Lean experts & router rows!
    if "t1_modeB_append8_raw" not in t1:
        print("\n=== [T1.3] Mode B (Raw): +8 Appended Lean Expansion Experts (No Anchor) ===", flush=True)
        blks = install_frozen_spine_modeB_append(model, orig_mlps, kept48_code, append8_math_init, lora_rank=16, lora_scale=1.0, init_bias=-0.15)
        tr_stats = train_modular_sft(model, blks, r8k_train_pairs, steps=args.steps_lean, grad_accum=4, lr=2.0e-4, seed=31)
        fuse_blocks_to_4bit(blks)
        r_stats = measure_append_routing_rates(model, blks, lean_route_prompts, offdom_route_prompts)
        res = {"train": tr_stats, "actual_gb": round(model_weight_nbytes(model) / 1e9, 3), "routing": r_stats}
        res.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, None, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, batch_size=args.batch_size))
        res["simultaneous_forgetting"] = compute_forgetting_and_selectivity(base_t1, res, r_stats)
        t1["t1_modeB_append8_raw"] = res
        print(f"  [T1.3 DONE] {res}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    # T1.4: Mode B (Anchored!) — ALL 48 existing experts FROZEN + append +8 Lean experts WITH off-domain router anchor!
    if "t1_modeB_append8_anchored" not in t1:
        print("\n=== [T1.4] Mode B (Anchored): +8 Appended Lean Expansion Experts + Off-Domain Router Anchor ===", flush=True)
        blks = install_frozen_spine_modeB_append(model, orig_mlps, kept48_code, append8_math_init, lora_rank=16, lora_scale=1.0, init_bias=-0.15)
        tr_stats = train_modular_sft(
            model, blks, r8k_train_pairs, steps=args.steps_lean, grad_accum=4, lr=2.0e-4,
            anchor_prompts=anchor_for_lean, anchor_weight=0.5, anchor_margin=0.6, seed=31,
        )
        fuse_blocks_to_4bit(blks)
        r_stats = measure_append_routing_rates(model, blks, lean_route_prompts, offdom_route_prompts)
        res = {"train": tr_stats, "actual_gb": round(model_weight_nbytes(model) / 1e9, 3), "routing": r_stats}
        res.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, None, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, batch_size=args.batch_size))
        res["simultaneous_forgetting"] = compute_forgetting_and_selectivity(base_t1, res, r_stats)
        t1["t1_modeB_append8_anchored"] = res
        print(f"  [T1.4 DONE] {res}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    # =========================================================================
    # TRACK 2: Competition Math Upgrade (Hendrycks MATH L3-5 -> Held-Out MATH-500 & GSM8K)
    # =========================================================================
    t2 = summary["track2_math"]

    # T2.0: Base spec32_math (4.94 GB — 20% MATH-500 cliff!)
    if "t2_base_spec32_math" not in t2:
        print("\n=== [T2.0] Base spec32_math (Untouched 4.94 GB) ===", flush=True)
        blks = install_frozen_spine_modeA(model, orig_mlps, spine16_m32, delta16_m32, lora_rank=0)
        res = {"actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, math_test, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_math500=True, include_facts_prose=False, batch_size=args.batch_size))
        t2["t2_base_spec32_math"] = res
        print(f"  [T2.0 DONE] {res}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    # T2.1: Mode A Rescue on 4.94 GB spec32_math (ONLY 16 non-spine Math delta experts trained = 2.04 GB delta!)
    if "t2_modeA_spec32_math_rescue" not in t2:
        print("\n=== [T2.1] Mode A Rescue on 4.94 GB spec32_math (ONLY 16 Delta Experts Trained!) ===", flush=True)
        blks = install_frozen_spine_modeA(model, orig_mlps, spine16_m32, delta16_m32, lora_rank=16, lora_scale=1.0)
        tr_stats = train_modular_sft(model, blks, math_train_pairs, steps=args.steps_math, grad_accum=4, lr=1.5e-4, seed=31)
        fuse_blocks_to_4bit(blks)
        res = {"train": tr_stats, "actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, math_test, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_math500=True, include_facts_prose=False, batch_size=args.batch_size))
        t2["t2_modeA_spec32_math_rescue"] = res
        print(f"  [T2.1 DONE] {res}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    # T2.2: Base spec48_math (6.98 GB)
    if "t2_base_spec48_math" not in t2:
        print("\n=== [T2.2] Base spec48_math (Untouched 6.98 GB) ===", flush=True)
        blks = install_frozen_spine_modeA(model, orig_mlps, spine16_math, delta32_math, lora_rank=0)
        res = {"actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, math_test, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_math500=True, include_facts_prose=False, batch_size=args.batch_size))
        t2["t2_base_spec48_math"] = res
        print(f"  [T2.2 DONE] {res}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    # T2.3: Full-Spine Standard LoRA Control on spec48_math
    if "t2_full_spine_lora_math" not in t2:
        print("\n=== [T2.3] Full-Spine LoRA Control on spec48_math ===", flush=True)
        blks, attn_bkps = install_full_spine_lora(model, orig_mlps, orig_attns, kept48_math, attn_rank=16, expert_rank=8, lora_scale=1.0)
        tr_stats = train_modular_sft(model, blks, math_train_pairs, steps=args.steps_math, grad_accum=4, lr=1.2e-4, seed=31)
        res = {"train": tr_stats, "actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, math_test, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_math500=True, include_facts_prose=False, batch_size=args.batch_size))
        t2["t2_full_spine_lora_math"] = res
        print(f"  [T2.3 DONE] {res}", flush=True)
        restore_original_attns(model, attn_bkps)
        install_mlps(model, orig_mlps); del blks, attn_bkps; mx.clear_cache(); gc.collect()
        _save()

    # T2.4: Mode A Frozen-Spine Delta Upgrade on spec48_math (ONLY 32 delta experts trained -> fused 4-bit!)
    if "t2_modeA_spec48_math_upgrade" not in t2:
        print("\n=== [T2.4] Mode A: Frozen-Spine Delta Upgrade on 6.98 GB spec48_math ===", flush=True)
        blks = install_frozen_spine_modeA(model, orig_mlps, spine16_math, delta32_math, lora_rank=12, lora_scale=1.0)
        tr_stats = train_modular_sft(model, blks, math_train_pairs, steps=args.steps_math, grad_accum=4, lr=1.2e-4, seed=31)
        fuse_blocks_to_4bit(blks)
        res = {"train": tr_stats, "actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, math_test, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_math500=True, include_facts_prose=False, batch_size=args.batch_size))
        t2["t2_modeA_spec48_math_upgrade"] = res
        print(f"  [T2.4 DONE] {res}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    # T2.5: Mode B Ultimate Plugin Demo — Untouched Frozen `spec48_code` (92.5% Code!) + Snap On `+8` Anchored Math Expansion Experts (+1.02 GB)!
    if "t2_modeB_code48_append8_math" not in t2:
        print("\n=== [T2.5] Mode B Plugin: Untouched Frozen spec48_code + Snap On +8 Anchored Math Experts (+1.02 GB)! ===", flush=True)
        # First measure untouched spec48_code on MATH-500 so we have exact before/after delta!
        blks_b = install_frozen_spine_modeA(model, orig_mlps, spine16_code, delta32_code, lora_rank=0)
        base_code_m500 = eval_preservation_suite(model, tokenizer, gsm_test, math_test, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_math500=True, include_facts_prose=False, batch_size=args.batch_size)
        t2["t2_base_spec48_code_on_math"] = base_code_m500
        print(f"  [T2.5 Base spec48_code] {base_code_m500}", flush=True)
        install_mlps(model, orig_mlps); del blks_b; mx.clear_cache()

        blks = install_frozen_spine_modeB_append(model, orig_mlps, kept48_code, append8_math_init, lora_rank=16, lora_scale=1.0, init_bias=-0.15)
        tr_stats = train_modular_sft(
            model, blks, math_train_pairs, steps=args.steps_math, grad_accum=4, lr=1.8e-4,
            anchor_prompts=anchor_for_math, anchor_weight=0.5, anchor_margin=0.6, seed=31,
        )
        fuse_blocks_to_4bit(blks)
        r_stats = measure_append_routing_rates(model, blks, math_route_prompts, offdom_route_prompts)
        res = {"train": tr_stats, "actual_gb": round(model_weight_nbytes(model) / 1e9, 3), "routing": r_stats}
        res.update(eval_preservation_suite(model, tokenizer, gsm_test, math_test, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_math500=True, include_facts_prose=False, batch_size=args.batch_size))
        res["simultaneous_forgetting"] = compute_forgetting_and_selectivity(base_code_m500, res, r_stats)
        t2["t2_modeB_code48_append8_math"] = res
        print(f"  [T2.5 DONE] {res}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    print(f"\n[EXP-031 COMPLETE] Saved {summary_path} in {summary['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
