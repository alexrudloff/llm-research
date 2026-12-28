"""EXP-032: Cross-Model Qwen4->Qwen3 Verified Teacher-to-Module Distillation, HOPE 2nd-Order
Co-Activation Pruning, and GEMQ Router-Only Recalibration on 4.94 GB (12.36x) Mixed-Precision Packs (MLX Metal).

Three focused experiments pushing modular MoE architecture & module-only fine-tuning to the frontier:
  - Part A (Cross-Model Teacher->Frozen-Spine Module Distillation):
      Use Qwen4-35B-A3B (67.5% MATH-500) as a live teacher over 240 disjoint Hendrycks MATH L3-5 problems,
      filter strictly by exact answer verification (`answers_match`), and fine-tune ONLY Qwen3-30B-A3B's
      frozen-spine specialist Math delta experts (spec32 4.94 GB & spec48 6.98 GB) — directly testing
      whether Qwen4 can generate a drop-in upgraded Math module for a frozen Qwen3 spine!
  - Part B (HOPE 2nd-Order Co-Activation Pruning vs 1st-Order REAP):
      Collect exact (48, 128, 128) pairwise co-activation synergy matrices on Qwen3-30B-A3B and race
      HOPE 2nd-order cooperative selection (`alpha=0.5`) against 1st-order REAP (`alpha=0.0`) at exact
      iso-GB `32/128 (4.94 GB)` and `48/128 (6.98 GB)` on GSM8K, MATH-500, and Code-40.
  - Part C (GEMQ Router-Only KL Recalibration at 4.94 GB = 12.36x Compression):
      Freeze 100% of weights inside our EXP-030 4.94 GB champion (`12@4b + 36@2b(g64) + Hadamard`) and
      recalibrate ONLY the tiny 4.7M-param router gates via top-32 teacher KL against untouched 17.18 GB
      Qwen3-30B-A3B to test whether repairing low-bit routing drift lifts 4.94 GB MATH-500 & Code-40!
"""

from __future__ import annotations

import argparse
import gc
import json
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
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask

from jepa_lm.exp024_benchmarks import (
    answers_match,
    extract_final_answer,
    load_math_benchmarks_from_json,
)
from jepa_lm.exp024_moe_strip_and_cartridges import (
    MATH_SYS,
    _project_logits,
    format_chat_ids,
    greedy_generate_batched,
    model_weight_nbytes,
)
from jepa_lm.exp025_frontier_bench import verify_python_solution
from jepa_lm.exp028_modular_moe_skill_atlas import CODE_SYS
from jepa_lm.exp028_skill_atlas_bench import (
    build_5domain_calibration_sets,
    build_extended_python_coding_bench_40,
)
from jepa_lm.exp030_lowbit_mixed_precision_packs import (
    build_arm_moe_layers,
    install_mlps,
)
from jepa_lm.exp030_quant_ops import build_orthogonal_hadamard, select_ordered_kept_experts
from jepa_lm.exp031_expert_sft_ops import partition_spine_and_delta_experts
from jepa_lm.exp031_frozen_spine_expert_sft import (
    _dequantize_gate_rows_fp32,
    build_supervised_tokens,
    fuse_blocks_to_4bit,
    install_frozen_spine_modeA,
    train_modular_sft,
)
from jepa_lm.exp032_hope_gemq_ops import (
    compute_pair_energy_retention,
    filter_verified_teacher_traces,
    select_hope_cooperative_experts,
)


# =============================================================================
# 1. Part A Helper: Generate Verified Qwen4-35B Teacher CoT Traces on Disjoint MATH
# =============================================================================


def generate_qwen4_verified_math_traces(
    qwen4_path: str,
    math_train_rows: list[dict[str, Any]],
    heldout_math_test: list[dict[str, Any]],
    out_json: Path,
    limit: int = 240,
    batch_size: int = 8,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Run Qwen4-35B-A3B as teacher over `limit` disjoint MATH L3-5 problems and keep exact-verified traces!"""
    if out_json.exists():
        saved = json.loads(out_json.read_text())
        if len(saved.get("verified_traces", [])) >= 60:
            print(f"[PART A] Reusing {len(saved['verified_traces'])} cached Qwen4 verified traces from {out_json}", flush=True)
            return saved["verified_traces"], saved["stats"]

    from jepa_lm.exp027_qwen4_ple_reap_cartridges import (
        format_qwen4_chat_ids,
        greedy_generate_qwen4_batched,
        load_qwen4_model,
    )

    t0 = time.perf_counter()
    print(f"[PART A] Loading Qwen4-35B-A3B teacher from {qwen4_path} ...", flush=True)
    vlm, tok, _ = load_qwen4_model(qwen4_path)
    lm = vlm.language_model
    sub = math_train_rows[:limit]
    prompts = [format_qwen4_chat_ids(tok, r["problem"], MATH_SYS) for r in sub]
    print(f"[PART A] Generating Qwen4 teacher CoT solutions for {len(sub)} disjoint MATH L3-5 problems ...", flush=True)
    gens, tps = greedy_generate_qwen4_batched(lm, tok, prompts, max_tokens=768, batch_size=batch_size)

    del vlm, lm, tok
    mx.clear_cache()
    gc.collect()

    candidates: list[dict[str, str]] = []
    for r, g in zip(sub, gens):
        gold = extract_final_answer(str(r.get("solution", "")))
        candidates.append({
            "problem": r["problem"],
            "gold": gold,
            "level": str(r.get("level", "")),
            "teacher_solution": g,
        })

    verified, stats = filter_verified_teacher_traces(
        candidates, [x["question"] for x in heldout_math_test], min_chars=80, max_chars=3600
    )
    stats["teacher_tps"] = round(tps, 1)
    stats["gen_wall_sec"] = round(time.perf_counter() - t0, 1)
    out_json.write_text(json.dumps({"stats": stats, "verified_traces": verified}, indent=2))
    print(f"[PART A] Qwen4 teacher trace stats: {stats}", flush=True)
    return verified, stats


# =============================================================================
# 2. Part B Helper: Exact 1st-Order REAP + 2nd-Order Co-Activation Synergy Collector
# =============================================================================


def collect_reap_and_coactivation_qwen3(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    max_seq_len: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect exact `(48, 128)` 1st-order REAP `S` AND `(48, 128, 128)` 2nd-order pairwise co-activation `C`!"""
    n_layers = len(model.model.layers)
    n_exp = int(model.model.layers[0].mlp.num_experts)
    s1 = np.zeros((n_layers, n_exp), dtype=np.float64)
    c2 = np.zeros((n_layers, n_exp, n_exp), dtype=np.float64)

    for txt in texts:
        ids = tokenizer.encode(txt)[:max_seq_len]
        if len(ids) < 4:
            continue
        h = model.model.embed_tokens(mx.array([ids], dtype=mx.int32))
        mask = create_attention_mask(h, None)
        for li, layer in enumerate(model.model.layers):
            r = layer.self_attn(layer.input_layernorm(h), mask, None)
            h_mid = h + r
            h_ln = layer.post_attention_layernorm(h_mid)
            m = layer.mlp

            gates = mx.softmax(m.gate(h_ln), axis=-1, precise=True)
            k = m.top_k
            inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if m.norm_topk_prob:
                scores = scores / mx.sum(scores, axis=-1, keepdims=True)
            y_exp = m.switch_mlp(h_ln, inds)  # (1, T, k, D)
            norms = mx.sqrt(mx.sum(y_exp.astype(mx.float32) ** 2, axis=-1) + 1e-12)  # (1, T, k)
            contrib = (scores.astype(mx.float32) * norms)[0]  # (T, k)
            inds_np = np.asarray(inds[0])  # (T, k)
            contrib_np = np.asarray(contrib)  # (T, k)

            # Accumulate 1st-order REAP and 2nd-order pairwise co-activation synergy efficiently via dense (T, E) matmul!
            t_len = inds_np.shape[0]
            dense = np.zeros((t_len, n_exp), dtype=np.float32)
            rows = np.arange(t_len)[:, None]
            np.add.at(dense, (rows, inds_np), contrib_np)
            s1[li] += dense.sum(axis=0, dtype=np.float64)
            c2[li] += (dense.T @ dense).astype(np.float64)

            y_sum = (y_exp * scores[..., None]).sum(axis=-2).astype(h_mid.dtype)
            h = h_mid + y_sum
            mx.eval(h)
        mx.clear_cache()

    for li in range(n_layers):
        np.fill_diagonal(c2[li], 0.0)
    return s1.astype(np.float32), c2.astype(np.float32)


# =============================================================================
# 3. Part C Helper: GEMQ Router-Only Top-32 Teacher KL Recalibration (4.94 GB Pack!)
# =============================================================================


def collect_teacher_topk_targets(
    model: Any,
    tokenizer: Any,
    prompts_ids: list[list[int]],
    top_k_vocab: int = 32,
    max_seq_len: int = 192,
) -> list[tuple[list[int], np.ndarray, np.ndarray]]:
    """Pre-compute exact untouched-17.18GB-model top-32 vocab IDs & probabilities per token on calibration texts."""
    targets: list[tuple[list[int], np.ndarray, np.ndarray]] = []
    for ids in prompts_ids:
        seq = ids[:max_seq_len]
        if len(seq) < 8:
            continue
        x = mx.array([seq], dtype=mx.int32)
        logits = _project_logits(model, model.model(x))[0].astype(mx.float32)  # (T, V)
        # Extract top-K vocab indices and normalized probabilities
        top_idx = mx.argpartition(logits, kth=-top_k_vocab, axis=-1)[..., -top_k_vocab:]
        top_lg = mx.take_along_axis(logits, top_idx, axis=-1)
        top_p = mx.softmax(top_lg, axis=-1, precise=True)
        mx.eval(top_idx, top_p)
        targets.append((seq, np.asarray(top_idx, dtype=np.int32), np.asarray(top_p, dtype=np.float32)))
    mx.clear_cache()
    return targets


def gemq_recalibrate_routers_only(
    model: Any,
    blocks: list[Any],
    teacher_targets: list[tuple[list[int], np.ndarray, np.ndarray]],
    *,
    steps: int = 80,
    grad_accum: int = 4,
    lr: float = 5e-4,
    seed: int = 32,
) -> dict[str, Any]:
    """Freeze 100% of weights except the tiny 48 router `gate` matrices (4.7M params!) and match teacher top-32 KL!"""
    t0 = time.perf_counter()
    model.freeze()

    # Replace quantized 8-bit gates inside `blocks` with exact dequantized trainable fp32/bf16 nn.Linear gates
    for blk in blocks:
        g_old = blk.gate
        k_n = int(blk.num_experts)
        w_fp = _dequantize_gate_rows_fp32(g_old, mx.arange(k_n, dtype=mx.int32)).astype(mx.bfloat16)
        g_lin = nn.Linear(int(w_fp.shape[1]), k_n, bias=False)
        g_lin.weight = w_fp
        blk.gate = g_lin
        blk.gate.unfreeze()
        mx.eval(blk.gate.parameters())

    rng = np.random.default_rng(seed)
    schedule = optim.cosine_decay(lr, max(steps, 1), lr * 0.1)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.0)

    def kl_loss_fn(m: Any, x_in: mx.array, top_idx: mx.array, top_p: mx.array) -> mx.array:
        logits = _project_logits(m, m.model(x_in))[0].astype(mx.float32)  # (T, V)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        stu_top_lp = mx.take_along_axis(logits - lse, top_idx, axis=-1)  # (T, K)
        # Cross-entropy against teacher top-K distribution (exact KL up to constant teacher entropy!)
        return -mx.mean(mx.sum(top_p * stu_top_lp, axis=-1))

    val_and_grad = nn.value_and_grad(model, kl_loss_fn)

    def _add(a: Any, b: Any) -> Any:
        if isinstance(a, dict):
            return {k: _add(a[k], b[k]) for k in a}
        if isinstance(a, list):
            return [_add(x, y) for x, y in zip(a, b)]
        return a + b

    def _scale(a: Any, s: mx.array) -> Any:
        if isinstance(a, dict):
            return {k: _scale(v, s) for k, v in a.items()}
        if isinstance(a, list):
            return [_scale(v, s) for v in a]
        return a * s

    losses: list[float] = []
    n_t = len(teacher_targets)
    order = rng.permutation(n_t).tolist()
    ptr = 0
    for step in range(1, steps + 1):
        g_sum = None
        s_loss = 0.0
        for _ in range(grad_accum):
            if ptr >= len(order):
                order = rng.permutation(n_t).tolist()
                ptr = 0
            seq, tidx_np, tp_np = teacher_targets[order[ptr]]
            ptr += 1
            x_in = mx.array([seq], dtype=mx.int32)
            tidx = mx.array(tidx_np, dtype=mx.int32)
            tp = mx.array(tp_np, dtype=mx.float32)
            lval, grads = val_and_grad(model, x_in, tidx, tp)
            mx.eval(lval, grads)
            s_loss += float(lval.item()) / float(grad_accum)
            g_sum = grads if g_sum is None else _add(g_sum, grads)
        g_sum = _scale(g_sum, mx.array(1.0 / float(grad_accum), dtype=mx.float32))
        g_sum, _ = optim.clip_grad_norm(g_sum, max_norm=1.0)
        optimizer.update(model, g_sum)
        mx.eval(model.trainable_parameters(), optimizer.state)
        losses.append(s_loss)
        if step == 1 or step % 20 == 0 or step == steps:
            print(f"    [GEMQ] step {step:3d}/{steps}: kl_ce={s_loss:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Re-quantize calibrated gates back to 8-bit (g=64) so final byte footprint stays identical!
    for blk in blocks:
        blk.gate = nn.QuantizedLinear.from_linear(blk.gate, group_size=64, bits=8, mode="affine")
        mx.eval(blk.gate.parameters())
    mx.clear_cache()

    return {
        "steps": steps,
        "init_kl_ce": round(float(np.mean(losses[:4])), 4),
        "final_kl_ce": round(float(np.mean(losses[-6:])), 4),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }


# =============================================================================
# 4. Evaluators & Main Runner
# =============================================================================


def eval_math_and_code(
    model: Any,
    tokenizer: Any,
    gsm_test: list[dict[str, str]],
    math_test: list[dict[str, str]],
    code_bench_40: list[dict[str, str]],
    *,
    run_math: bool = True,
    run_code: bool = True,
    batch_size: int = 16,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if run_math:
        gp = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in gsm_test]
        gt, gtps = greedy_generate_batched(model, tokenizer, gp, max_tokens=512, batch_size=batch_size)
        out["gsm8k_acc"] = round(sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(gt, gsm_test)) / max(len(gsm_test), 1), 4)
        mp = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in math_test]
        mt, mtps = greedy_generate_batched(model, tokenizer, mp, max_tokens=768, batch_size=batch_size)
        out["math500_acc"] = round(sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(mt, math_test)) / max(len(math_test), 1), 4)
        out["math_tps"] = round(0.5 * (gtps + mtps), 1)
    if run_code:
        cp = [format_chat_ids(tokenizer, c["prompt"], CODE_SYS) for c in code_bench_40]
        ct, ctps = greedy_generate_batched(model, tokenizer, cp, max_tokens=576, batch_size=batch_size)
        c_flags = [int(verify_python_solution(t, c["tests"])) for t, c in zip(ct, code_bench_40)]
        out["code_40_pass1"] = round(sum(c_flags) / max(len(code_bench_40), 1), 4)
        out["code_core25_pass1"] = round(sum(c_flags[:25]) / 25.0, 4)
        out["code_hard15_pass1"] = round(sum(c_flags[25:]) / 15.0, 4)
        out["code_tps"] = round(ctps, 1)
    mx.clear_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-032: Qwen4->Qwen3 Module Distillation + HOPE 2nd-Order + GEMQ Router Recalibration")
    parser.add_argument("--model-30b-path", type=str, required=True)
    parser.add_argument("--model-qwen4-path", type=str, required=True)
    parser.add_argument("--reap-npz", type=str, default="runs/exp028_modular_moe/reap_5domain_qwen3_30b.npz")
    parser.add_argument("--math-cache-dir", type=str, default="runs/exp024_moe_strip_cartridges")
    parser.add_argument("--math-train-json", type=str, default="runs/exp031_frozen_spine_experts/datasets/math_train_400.json")
    parser.add_argument("--out-dir", type=str, default="runs/exp032_distill_hope_gemq")
    parser.add_argument("--teacher-limit", type=int, default=200)
    parser.add_argument("--distill-steps", type=int, default=120)
    parser.add_argument("--gemq-steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "exp032_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if (args.resume and summary_path.exists()) else {}
    summary.setdefault("partA_qwen4_to_qwen3_distill", {})
    summary.setdefault("partB_hope_2nd_order", {})
    summary.setdefault("partC_gemq_router_recal", {})

    t_global = time.perf_counter()

    def _save() -> None:
        summary["total_wall_sec"] = round(time.perf_counter() - t_global, 1)
        summary_path.write_text(json.dumps(summary, indent=2))

    # Load shared eval benchmarks
    _, gsm_test, math_test = load_math_benchmarks_from_json(
        args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=40, math_limit=40
    )
    code_bench_40 = build_extended_python_coding_bench_40()
    math_train_400 = json.loads(Path(args.math_train_json).read_text())

    # -------------------------------------------------------------------------
    # PART A.0: Generate verified Qwen4-35B teacher traces BEFORE loading Qwen3!
    # -------------------------------------------------------------------------
    traces_json = out_dir / "qwen4_verified_math_traces.json"
    verified_traces, t_stats = generate_qwen4_verified_math_traces(
        args.model_qwen4_path, math_train_400, math_test, traces_json, limit=args.teacher_limit, batch_size=8
    )
    summary["partA_qwen4_to_qwen3_distill"]["teacher_stats"] = t_stats
    _save()

    # Load Qwen3-30B-A3B once for Parts A, B, and C!
    print(f"\n[EXP-032] Loading Qwen3-30B-A3B from {args.model_30b_path} ...", flush=True)
    model, tokenizer = mlx_load(args.model_30b_path)
    orig_mlps = [layer.mlp for layer in model.model.layers]

    reap_npz = np.load(args.reap_npz)
    eff_unified = reap_npz["eff_unified"]
    eff_math = reap_npz["eff_math"]
    eff_code = reap_npz["eff_code"]

    h_in_f32 = mx.array(build_orthogonal_hadamard(2048, seed=302048), dtype=mx.float32)
    h_mid_f32 = mx.array(build_orthogonal_hadamard(768, seed=300768), dtype=mx.float32)
    h_in_bf16 = h_in_f32.astype(mx.bfloat16)
    h_mid_bf16 = h_mid_f32.astype(mx.bfloat16)
    mx.eval(h_in_f32, h_mid_f32, h_in_bf16, h_mid_bf16)

    # -------------------------------------------------------------------------
    # PART A: Cross-Model Qwen4 -> Qwen3 Frozen-Spine Math Delta Distillation!
    # -------------------------------------------------------------------------
    pa = summary["partA_qwen4_to_qwen3_distill"]
    distill_pairs = [
        p for r in verified_traces
        if (p := build_supervised_tokens(tokenizer, r["problem"], r["solution"], MATH_SYS, max_seq_len=960)) is not None
    ]
    print(f"[PART A] Built {len(distill_pairs)} verified Qwen4 CoT training pairs for Qwen3 frozen-spine SFT!", flush=True)

    for tag, k_tot, rank in [("spec32_494gb", 32, 16), ("spec48_698gb", 48, 12)]:
        if tag in pa:
            continue
        print(f"\n=== [PART A: {tag}] Qwen4->Qwen3 Frozen-Spine Mode A Math Delta Distillation ===", flush=True)
        sp, dl = partition_spine_and_delta_experts(eff_unified, eff_math, k_total=k_tot, k_spine=16)
        blks = install_frozen_spine_modeA(model, orig_mlps, sp, dl, lora_rank=rank, lora_scale=1.0)
        tr_stats = train_modular_sft(model, blks, distill_pairs, steps=args.distill_steps, grad_accum=4, lr=1.2e-4, seed=32)
        # Per EXP-031B discovery: evaluate zero-loss Pre-Fuse (tiny delta overlay) BEFORE 4-bit rounding,
        # AND measure 8-bit fused (zero-loss) vs 4-bit fused!
        res = {"train": tr_stats, "actual_gb_prefuse": round(model_weight_nbytes(model) / 1e9, 3)}
        res["prefuse"] = eval_math_and_code(model, tokenizer, gsm_test, math_test, code_bench_40, run_math=True, run_code=False, batch_size=args.batch_size)
        fuse_blocks_to_4bit(blks)
        res["actual_gb_4bit_fused"] = round(model_weight_nbytes(model) / 1e9, 3)
        res["fused_4bit"] = eval_math_and_code(model, tokenizer, gsm_test, math_test, code_bench_40, run_math=True, run_code=False, batch_size=args.batch_size)
        # Keep top-level keys pointing to zero-loss prefuse result
        res.update(res["prefuse"])
        pa[tag] = res
        print(f"  [PART A {tag} DONE] {res}", flush=True)
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    # -------------------------------------------------------------------------
    # PART B: HOPE 2nd-Order Co-Activation Pruning vs 1st-Order REAP!
    # -------------------------------------------------------------------------
    pb = summary["partB_hope_2nd_order"]
    cals = build_5domain_calibration_sets(Path(args.math_cache_dir) / "gsm8k_train.json")
    coact_path = out_dir / "coact_2nd_qwen3_30b.npz"
    if coact_path.exists():
        cz = np.load(coact_path)
        s1_math, c2_math = cz["s1_math"], cz["c2_math"]
        s1_code, c2_code = cz["s1_code"], cz["c2_code"]
    else:
        print("\n=== [PART B] Collecting Exact 1st-Order REAP + 2nd-Order Co-Activation Matrices (Math & Code) ===", flush=True)
        t_c = time.perf_counter()
        s1_math, c2_math = collect_reap_and_coactivation_qwen3(model, tokenizer, cals["math"], max_seq_len=256)
        s1_code, c2_code = collect_reap_and_coactivation_qwen3(model, tokenizer, cals["code"], max_seq_len=256)
        np.savez_compressed(coact_path, s1_math=s1_math, c2_math=c2_math, s1_code=s1_code, c2_code=c2_code)
        print(f"  [PART B] Collected 2nd-order co-activation matrices in {time.perf_counter()-t_c:.1f}s", flush=True)

    for k_keep in (32, 48):
        for method, alpha in [("reap_1st", 0.0), ("hope_2nd_a05", 0.5), ("hope_2nd_a08", 0.8)]:
            arm_key = f"k{k_keep}_{method}"
            if arm_key in pb:
                continue
            print(f"\n=== [PART B: {arm_key}] ===", flush=True)
            k_math = select_hope_cooperative_experts(s1_math, c2_math, k_keep=k_keep, alpha=alpha, seed_top=8)
            k_code = select_hope_cooperative_experts(s1_code, c2_code, k_keep=k_keep, alpha=alpha, seed_top=8)
            ret_m = compute_pair_energy_retention(s1_math, c2_math, k_math)
            ret_c = compute_pair_energy_retention(s1_code, c2_code, k_code)

            # Evaluate math
            blks_m = build_arm_moe_layers(
                orig_mlps, [k_math[li] for li in range(len(orig_mlps))],
                k_hi=None, hi_bits=4, hi_group_size=64, hi_hadamard=False,
                h_in_f32=h_in_f32, h_mid_f32=h_mid_f32, h_in_bf16=h_in_bf16, h_mid_bf16=h_mid_bf16,
            )
            install_mlps(model, blks_m)
            gb = round(model_weight_nbytes(model) / 1e9, 3)
            m_res = eval_math_and_code(model, tokenizer, gsm_test, math_test, code_bench_40, run_math=True, run_code=False, batch_size=args.batch_size)
            install_mlps(model, orig_mlps); del blks_m; mx.clear_cache()

            # Evaluate code
            blks_c = build_arm_moe_layers(
                orig_mlps, [k_code[li] for li in range(len(orig_mlps))],
                k_hi=None, hi_bits=4, hi_group_size=64, hi_hadamard=False,
                h_in_f32=h_in_f32, h_mid_f32=h_mid_f32, h_in_bf16=h_in_bf16, h_mid_bf16=h_mid_bf16,
            )
            install_mlps(model, blks_c)
            c_res = eval_math_and_code(model, tokenizer, gsm_test, math_test, code_bench_40, run_math=False, run_code=True, batch_size=args.batch_size)
            install_mlps(model, orig_mlps); del blks_c; mx.clear_cache(); gc.collect()

            pb[arm_key] = {"actual_gb": gb, "alpha": alpha, "ret_math": ret_m, "ret_code": ret_c, **m_res, **c_res}
            print(f"  [PART B {arm_key} DONE] {pb[arm_key]}", flush=True)
            _save()

    # -------------------------------------------------------------------------
    # PART C: GEMQ Router-Only KL Recalibration on 4.94 GB (12.36x!) Mixed-Precision Hadamard Pack!
    # -------------------------------------------------------------------------
    pc = summary["partC_gemq_router_recal"]
    for dom, eff_dom, cal_texts, run_m, run_c in [
        ("math", eff_math, cals["math"], True, False),
        ("code", eff_code, cals["code"], False, True),
    ]:
        if dom in pc:
            continue
        print(f"\n=== [PART C: GEMQ 4.94 GB ({dom})] Precomputing Untouched Teacher Top-32 KL Targets ===", flush=True)
        install_mlps(model, orig_mlps)
        cal_ids = [tokenizer.encode(t) for t in cal_texts]
        teacher_tgts = collect_teacher_topk_targets(model, tokenizer, cal_ids, top_k_vocab=32, max_seq_len=192)

        kept_dom = select_ordered_kept_experts(eff_dom, 48)
        blks = build_arm_moe_layers(
            orig_mlps, kept_dom, k_hi=12, hi_bits=4, hi_group_size=64, hi_hadamard=False,
            lo_bits=2, lo_group_size=64, lo_hadamard=True,
            h_in_f32=h_in_f32, h_mid_f32=h_mid_f32, h_in_bf16=h_in_bf16, h_mid_bf16=h_mid_bf16,
        )
        install_mlps(model, blks)
        gb_before = round(model_weight_nbytes(model) / 1e9, 3)
        before = eval_math_and_code(model, tokenizer, gsm_test, math_test, code_bench_40, run_math=run_m, run_code=run_c, batch_size=args.batch_size)
        print(f"  [PART C {dom} BEFORE GEMQ ({gb_before:.2f} GB)] {before}", flush=True)

        gemq_stats = gemq_recalibrate_routers_only(model, blks, teacher_tgts, steps=args.gemq_steps, grad_accum=4, lr=5e-4, seed=32)
        gb_after = round(model_weight_nbytes(model) / 1e9, 3)
        after = eval_math_and_code(model, tokenizer, gsm_test, math_test, code_bench_40, run_math=run_m, run_code=run_c, batch_size=args.batch_size)
        print(f"  [PART C {dom} AFTER GEMQ ({gb_after:.2f} GB)] {after}", flush=True)

        pc[dom] = {"gb_before": gb_before, "gb_after": gb_after, "before": before, "gemq_train": gemq_stats, "after": after}
        install_mlps(model, orig_mlps); del blks; mx.clear_cache(); gc.collect()
        _save()

    print(f"\n[EXP-032 COMPLETE] Saved {summary_path} in {summary['total_wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
