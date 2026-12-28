"""EXP-028: 5-Domain MoE Skill-Atlas, Single-Task Specialist Expert Packs, Zero-Shot Pack Union, & Live NVMe Delta-Swap.

Systematically answers Unknowns #1, #2, and #3 on the roadmap to frontier intelligence on a laptop:
  - Unknown #1: Does a Single-Task Specialist Expert Pack (Math-Only, Code-Only, Tool-Only, Facts-Only,
    Prose-Only) shrink dramatically further than a Unified Multi-Task Core (`50% -> 37.5% -> 25% -> 18.75% -> 12.5%`)?
  - Unknown #2: Do two Specialist Packs compose zero-shot via set Union (`Math ∪ Code`, `Math ∪ Facts`, `Code ∪ Tool`),
    and how fast is live NVMe SSD Delta-Expert Hot-Swapping while keeping the Universal Spine pinned in Metal RAM?
  - Unknown #3: Does single-task modularity tighten with finer MoE granularity — comparing `128`-expert
    `Qwen3-30B-A3B-Instruct-2507-4bit` (`--mode run_qwen3`) directly against `256`-expert `Qwen4-35B-A3B` (`--mode run_qwen4`)?
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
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

from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.exp024_benchmarks import (
    answers_match,
    build_extended_world_knowledge_suite,
    extract_final_answer,
    load_math_benchmarks_from_json,
    select_kept_experts,
)
from jepa_lm.exp025_frontier_bench import (
    TOOL_CATALOG_SYSTEM,
    build_tool_use_bench,
    verify_python_solution,
    verify_tool_call_response,
)
from jepa_lm.exp028_skill_atlas_bench import (
    DOMAINS_5,
    analyze_5way_skill_atlas,
    build_5domain_calibration_sets,
    build_extended_python_coding_bench_40,
    build_heldout_prose_eval_40,
    build_modular_pack_plan,
    compute_union_expert_sets,
)

CODE_SYS = "Write clean, self-contained Python 3 code solving the task. Put the final function inside a single ```python code block."


# =============================================================================
# 1. Domain-Specific Evaluators (Qwen3 MLX & Qwen4 MLX-VLM)
# =============================================================================


def evaluate_prose_ppl_qwen3(model: Any, tokenizer: Any, passages: list[str]) -> dict[str, float]:
    """Exact token-weighted cross-entropy NLL and perplexity on 40 unseen prose passages (Qwen3)."""
    from jepa_lm.exp024_moe_strip_and_cartridges import _project_logits

    total_nll = 0.0
    total_toks = 0
    for txt in passages:
        ids = tokenizer.encode(txt)
        if len(ids) < 4:
            continue
        x = mx.array([ids[:-1]], dtype=mx.int32)
        tgt = mx.array(ids[1:], dtype=mx.int32)[:, None]
        h = model.model(x)
        logits = _project_logits(model, h)[0].astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        lp = logits - lse
        tok_nll = -mx.take_along_axis(lp, tgt, axis=-1).squeeze(-1)
        total_nll += float(mx.sum(tok_nll).item())
        total_toks += len(ids) - 1
    mean_nll = total_nll / max(total_toks, 1)
    mx.clear_cache()
    return {"prose_nll": round(mean_nll, 4), "prose_ppl": round(math.exp(min(mean_nll, 20.0)), 3)}


def evaluate_prose_ppl_qwen4(lm: Any, tokenizer: Any, passages: list[str]) -> dict[str, float]:
    """Exact token-weighted cross-entropy NLL and perplexity on 40 unseen prose passages (Qwen4)."""
    total_nll = 0.0
    total_toks = 0
    for txt in passages:
        ids = tokenizer.encode(txt)
        if len(ids) < 4:
            continue
        x = mx.array([ids[:-1]], dtype=mx.int32)
        tgt = mx.array(ids[1:], dtype=mx.int32)[:, None]
        logits = lm(x, cache=lm.make_cache()).logits[0].astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1, keepdims=True)
        lp = logits - lse
        tok_nll = -mx.take_along_axis(lp, tgt, axis=-1).squeeze(-1)
        total_nll += float(mx.sum(tok_nll).item())
        total_toks += len(ids) - 1
    mean_nll = total_nll / max(total_toks, 1)
    mx.clear_cache()
    return {"prose_nll": round(mean_nll, 4), "prose_ppl": round(math.exp(min(mean_nll, 20.0)), 3)}


def eval_domains_qwen3(
    model: Any,
    tokenizer: Any,
    domains: tuple[str, ...],
    gsm_test: list[dict[str, str]],
    math_test: list[dict[str, str]],
    code_bench_40: list[dict[str, str]],
    tool_bench_20: list[dict[str, Any]],
    facts_core_60: list[dict[str, str]],
    facts_lt_60: list[dict[str, str]],
    prose_eval_40: list[str],
    synth_bench: dict[str, Any],
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate selected domains on Qwen3-30B-A3B."""
    from jepa_lm.exp024_moe_strip_and_cartridges import (
        MATH_SYS,
        evaluate_choice_task_mlx,
        evaluate_world_facts,
        format_chat_ids,
        greedy_generate_batched,
    )

    out: dict[str, Any] = {}
    if "math" in domains:
        gp = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in gsm_test]
        gt, gtps = greedy_generate_batched(model, tokenizer, gp, max_tokens=512, batch_size=batch_size)
        g_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(gt, gsm_test))
        mp = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in math_test]
        mt, mtps = greedy_generate_batched(model, tokenizer, mp, max_tokens=768, batch_size=batch_size)
        m_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(mt, math_test))
        out["gsm8k_acc"] = round(g_ok / max(len(gsm_test), 1), 4)
        out["math500_acc"] = round(m_ok / max(len(math_test), 1), 4)
        out["math_tps"] = round(0.5 * (gtps + mtps), 1)
    if "code" in domains:
        cp = [format_chat_ids(tokenizer, c["prompt"], CODE_SYS) for c in code_bench_40]
        ct, ctps = greedy_generate_batched(model, tokenizer, cp, max_tokens=576, batch_size=batch_size)
        c_flags = [int(verify_python_solution(t, c["tests"])) for t, c in zip(ct, code_bench_40)]
        out["code_40_pass1"] = round(sum(c_flags) / max(len(code_bench_40), 1), 4)
        out["code_core25_pass1"] = round(sum(c_flags[:25]) / 25.0, 4)
        out["code_hard15_pass1"] = round(sum(c_flags[25:]) / 15.0, 4)
        out["code_tps"] = round(ctps, 1)
    if "tool_use" in domains:
        tp = [format_chat_ids(tokenizer, t["prompt"], TOOL_CATALOG_SYSTEM) for t in tool_bench_20]
        tt, _ = greedy_generate_batched(model, tokenizer, tp, max_tokens=160, batch_size=batch_size)
        t_ok = sum(int(verify_tool_call_response(g, t["tool"], t["args"])) for g, t in zip(tt, tool_bench_20))
        out["tool_20_acc"] = round(t_ok / max(len(tool_bench_20), 1), 4)
    if "world_facts" in domains:
        fc = evaluate_world_facts(model, tokenizer, facts_core_60)
        fl = evaluate_world_facts(model, tokenizer, facts_lt_60)
        out["facts_core_60_acc"] = fc["acc"]
        out["facts_longtail_60_acc"] = fl["acc"]
        out["facts_120_acc"] = round(0.5 * (fc["acc"] + fl["acc"]), 4)
        out["facts_120_nll"] = round(0.5 * (fc["nll"] + fl["nll"]), 4)
    if "prose" in domains:
        pr = evaluate_prose_ppl_qwen3(model, tokenizer, prose_eval_40)
        out.update(pr)
        out["exact_copy_acc"] = evaluate_choice_task_mlx(model, tokenizer, synth_bench["exact_copy"], limit=40)
        out["mqar_acc"] = evaluate_choice_task_mlx(model, tokenizer, synth_bench["mqar"], limit=40)
    mx.clear_cache()
    return out


def eval_domains_qwen4(
    lm: Any,
    tokenizer: Any,
    domains: tuple[str, ...],
    gsm_test: list[dict[str, str]],
    math_test: list[dict[str, str]],
    code_bench_40: list[dict[str, str]],
    tool_bench_20: list[dict[str, Any]],
    facts_core_60: list[dict[str, str]],
    facts_lt_60: list[dict[str, str]],
    prose_eval_40: list[str],
    synth_bench: dict[str, Any],
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate selected domains on Qwen4-35B-A3B."""
    from jepa_lm.exp027_qwen4_ple_reap_cartridges import (
        MATH_SYS,
        evaluate_choice_task_qwen4,
        evaluate_world_facts_qwen4,
        format_qwen4_chat_ids,
        greedy_generate_qwen4_batched,
    )

    out: dict[str, Any] = {}
    if "math" in domains:
        gp = [format_qwen4_chat_ids(tokenizer, p["question"], MATH_SYS) for p in gsm_test]
        gt, gtps = greedy_generate_qwen4_batched(lm, tokenizer, gp, max_tokens=512, batch_size=batch_size)
        g_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(gt, gsm_test))
        mp = [format_qwen4_chat_ids(tokenizer, p["question"], MATH_SYS) for p in math_test]
        mt, mtps = greedy_generate_qwen4_batched(lm, tokenizer, mp, max_tokens=768, batch_size=batch_size)
        m_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(mt, math_test))
        out["gsm8k_acc"] = round(g_ok / max(len(gsm_test), 1), 4)
        out["math500_acc"] = round(m_ok / max(len(math_test), 1), 4)
        out["math_tps"] = round(0.5 * (gtps + mtps), 1)
    if "code" in domains:
        cp = [format_qwen4_chat_ids(tokenizer, c["prompt"], CODE_SYS) for c in code_bench_40]
        ct, ctps = greedy_generate_qwen4_batched(lm, tokenizer, cp, max_tokens=576, batch_size=batch_size)
        c_flags = [int(verify_python_solution(t, c["tests"])) for t, c in zip(ct, code_bench_40)]
        out["code_40_pass1"] = round(sum(c_flags) / max(len(code_bench_40), 1), 4)
        out["code_core25_pass1"] = round(sum(c_flags[:25]) / 25.0, 4)
        out["code_hard15_pass1"] = round(sum(c_flags[25:]) / 15.0, 4)
        out["code_tps"] = round(ctps, 1)
    if "tool_use" in domains:
        tp = [format_qwen4_chat_ids(tokenizer, t["prompt"], TOOL_CATALOG_SYSTEM) for t in tool_bench_20]
        tt, _ = greedy_generate_qwen4_batched(lm, tokenizer, tp, max_tokens=160, batch_size=batch_size)
        t_ok = sum(int(verify_tool_call_response(g, t["tool"], t["args"])) for g, t in zip(tt, tool_bench_20))
        out["tool_20_acc"] = round(t_ok / max(len(tool_bench_20), 1), 4)
    if "world_facts" in domains:
        fc = evaluate_world_facts_qwen4(lm, tokenizer, facts_core_60)
        fl = evaluate_world_facts_qwen4(lm, tokenizer, facts_lt_60)
        out["facts_core_60_acc"] = fc["acc"]
        out["facts_longtail_60_acc"] = fl["acc"]
        out["facts_120_acc"] = round(0.5 * (fc["acc"] + fl["acc"]), 4)
        out["facts_120_nll"] = round(0.5 * (fc["nll"] + fl["nll"]), 4)
    if "prose" in domains:
        pr = evaluate_prose_ppl_qwen4(lm, tokenizer, prose_eval_40)
        out.update(pr)
        out["exact_copy_acc"] = evaluate_choice_task_qwen4(lm, tokenizer, synth_bench["exact_copy"], limit=40)
        out["mqar_acc"] = evaluate_choice_task_qwen4(lm, tokenizer, synth_bench["mqar"], limit=40)
    mx.clear_cache()
    return out


# =============================================================================
# 2. Real Physical NVMe SSD Delta-Swap Engine & Parity Benchmark (Qwen3-30B-A3B!)
# =============================================================================


def _expert_tensor_attrs(mlp_mod: Any) -> list[tuple[str, Any, str]]:
    """Return `(key_suffix, module, attr_name)` for all expert-indexed axis-0 tensors in a Qwen3 MoE block."""
    items: list[tuple[str, Any, str]] = []
    for attr in ("weight", "scales", "biases"):
        if hasattr(mlp_mod.gate, attr) and getattr(mlp_mod.gate, attr) is not None:
            items.append((f"gate.{attr}", mlp_mod.gate, attr))
    for proj_name in ("gate_proj", "up_proj", "down_proj"):
        proj = getattr(mlp_mod.switch_mlp, proj_name)
        for attr in ("weight", "scales", "biases"):
            if hasattr(proj, attr) and getattr(proj, attr) is not None:
                items.append((f"switch_mlp.{proj_name}.{attr}", proj, attr))
    return items


def benchmark_live_nvme_delta_swap_qwen3(
    model_path: str,
    tokenizer: Any,
    kept_32_by_domain: dict[str, np.ndarray],
    pack_dir: Path,
    cleanup_packs: bool = True,
) -> dict[str, Any]:
    """Physically export Universal Spine + per-domain SSD Delta Packs, hot-swap live on Metal, & verify exact logit parity!"""
    from mlx_lm import load as mlx_load
    from jepa_lm.exp024_moe_strip_and_cartridges import (
        apply_expert_mask,
        format_chat_ids,
        install_maskable_moe_wrappers,
    )

    pack_dir.mkdir(parents=True, exist_ok=True)
    plan = build_modular_pack_plan(kept_32_by_domain, pin_min_domains=3)
    spine_idx: list[np.ndarray] = plan["spine_per_layer"]
    deltas_idx: dict[str, list[np.ndarray]] = plan["deltas_per_domain"]

    # 1. Load reference full model, compute exact masked reference logits for ALL 5 domains, & write NVMe packs!
    ref_model, _ = mlx_load(model_path)
    n_layers = len(ref_model.model.layers)

    # Save Universal Spine expert tensors (pinned permanently in RAM!) & per-domain Delta Packs to NVMe SSD!
    spine_tensors: dict[str, mx.array] = {}
    spine_bytes = 0
    for li in range(n_layers):
        mlp = ref_model.model.layers[li].mlp
        s_idx_np = spine_idx[li]
        s_idx = mx.array(s_idx_np, dtype=mx.int32)
        for suf, mod, attr in _expert_tensor_attrs(mlp):
            if len(s_idx_np) > 0:
                arr = getattr(mod, attr)[s_idx]
                mx.eval(arr)
                spine_tensors[f"L{li}.{suf}"] = arr
                spine_bytes += int(arr.nbytes)

    delta_files: dict[str, Path] = {}
    delta_sizes_gb: dict[str, float] = {}
    for d in DOMAINS_5:
        dtens: dict[str, mx.array] = {}
        dbytes = 0
        for li in range(n_layers):
            mlp = ref_model.model.layers[li].mlp
            d_idx_np = deltas_idx[d][li]
            if len(d_idx_np) == 0:
                continue
            d_idx = mx.array(d_idx_np, dtype=mx.int32)
            for suf, mod, attr in _expert_tensor_attrs(mlp):
                arr = getattr(mod, attr)[d_idx]
                mx.eval(arr)
                dtens[f"L{li}.{suf}"] = arr
                dbytes += int(arr.nbytes)
        p_out = pack_dir / f"delta_{d}.safetensors"
        mx.save_safetensors(str(p_out), dtens)
        delta_files[d] = p_out
        delta_sizes_gb[d] = round(dbytes / 1e9, 3)
        del dtens
        mx.clear_cache()

    # Capture reference masked logits on a real prompt for ALL 5 domains before freeing full model!
    test_ids = mx.array([format_chat_ids(tokenizer, "Explain how to compute 17 * 24 and return the result.")], dtype=mx.int32)
    wrapped = install_maskable_moe_wrappers(ref_model)
    ref_logits: dict[str, mx.array] = {}
    for d in DOMAINS_5:
        apply_expert_mask(wrapped, kept_32_by_domain[d])
        lg = ref_model(test_ids)[:, -1, :]
        mx.eval(lg)
        ref_logits[d] = mx.array(lg)
    # Restore clean unmasked underlying modules on `ref_model` so we can turn it into our live hot-swappable engine!
    for li, w in wrapped:
        ref_model.model.layers[li].mlp = w.inner
    del wrapped
    mx.clear_cache()

    # Precompute for each domain: (1) local positions inside `spine_idx[li]` belonging to `kept_32[d][li]`,
    # and (2) exact canonical sort permutation restoring original ascending expert order (eliminates bfloat16
    # top-k summation order drift across 48 layers -> bit-exact 0.000000 logit parity!).
    spine_pos_for_domain: dict[str, list[mx.array]] = {d: [] for d in DOMAINS_5}
    canon_perm_for_domain: dict[str, list[mx.array]] = {d: [] for d in DOMAINS_5}
    for d in DOMAINS_5:
        for li in range(n_layers):
            s_list = spine_idx[li].tolist()
            d_set = set(int(x) for x in kept_32_by_domain[d][li])
            local_pos = [i for i, e in enumerate(s_list) if e in d_set]
            kept_s_ids = [s_list[i] for i in local_pos]
            delta_ids = deltas_idx[d][li].tolist()
            combined_ids = kept_s_ids + delta_ids
            assert sorted(combined_ids) == sorted(d_set), f"Pack mismatch L{li} {d}"
            spine_pos_for_domain[d].append(mx.array(local_pos, dtype=mx.int32))
            canon_perm_for_domain[d].append(mx.array(np.argsort(combined_ids), dtype=mx.int32))

    # 2. Hot-swap live across domains (`math -> code -> world_facts -> tool_use -> prose -> math`)!
    #    Keep non-expert weights + `spine_tensors` pinned permanently in RAM; stream ONLY `delta_{d}.safetensors` from NVMe!
    swap_sequence = ["math", "code", "world_facts", "tool_use", "prose", "math", "code"]
    swap_timings_ms: list[dict[str, Any]] = []
    parity_by_domain: dict[str, dict[str, Any]] = {}

    for step_i, dom in enumerate(swap_sequence):
        t0 = time.perf_counter()
        delta_sd = mx.load(str(delta_files[dom]))
        t_load = time.perf_counter()

        to_eval = []
        for li in range(n_layers):
            mlp = ref_model.model.layers[li].mlp
            s_pos = spine_pos_for_domain[dom][li]
            perm = canon_perm_for_domain[dom][li]
            k_active = int(perm.shape[0])
            mlp.num_experts = k_active
            for suf, mod, attr in _expert_tensor_attrs(mlp):
                k_name = f"L{li}.{suf}"
                s_full = spine_tensors.get(k_name)
                s_arr = s_full[s_pos] if (s_full is not None and s_pos.shape[0] > 0) else None
                d_arr = delta_sd.get(k_name)
                if s_arr is not None and d_arr is not None:
                    merged = mx.concatenate([s_arr, d_arr], axis=0)[perm]
                elif s_arr is not None:
                    merged = s_arr[perm]
                else:
                    merged = d_arr[perm]
                setattr(mod, attr, merged)
                to_eval.append(merged)
        mx.eval(to_eval)
        t_done = time.perf_counter()
        del delta_sd, to_eval

        swap_timings_ms.append({
            "step": step_i,
            "target_domain": dom,
            "delta_gb": delta_sizes_gb[dom],
            "ssd_load_ms": round((t_load - t0) * 1000.0, 1),
            "metal_splice_ms": round((t_done - t_load) * 1000.0, 1),
            "total_swap_ms": round((t_done - t0) * 1000.0, 1),
        })

        if dom not in parity_by_domain:
            lg_live = ref_model(test_ids)[:, -1, :]
            mx.eval(lg_live)
            max_diff = float(mx.max(mx.abs(lg_live - ref_logits[dom])).item())
            argmax_eq = bool(int(mx.argmax(lg_live, axis=-1).item()) == int(mx.argmax(ref_logits[dom], axis=-1).item()))
            parity_by_domain[dom] = {"max_abs_logit_diff": round(max_diff, 6), "argmax_match": argmax_eq}

    del ref_model, spine_tensors, ref_logits
    mx.clear_cache()
    gc.collect()
    if cleanup_packs and pack_dir.exists():
        shutil.rmtree(pack_dir, ignore_errors=True)

    mean_swap_ms = round(float(np.mean([x["total_swap_ms"] for x in swap_timings_ms])), 1)
    return {
        "pin_min_domains": 3,
        "mean_spine_experts": plan["mean_spine_experts"],
        "spine_experts_gb": round(spine_bytes / 1e9, 3),
        "mean_delta_experts": plan["mean_delta_experts"],
        "delta_pack_gb_by_domain": delta_sizes_gb,
        "mean_total_swap_ms": mean_swap_ms,
        "swap_timings": swap_timings_ms,
        "live_parity_by_domain": parity_by_domain,
    }


# =============================================================================
# 3. Main CLI: Part A (`run_qwen3`, 128 experts) & Part B (`run_qwen4`, 256 experts)
# =============================================================================


def run_qwen3_part_a(args: argparse.Namespace, summary: dict[str, Any], summary_file: Path, out_path: Path) -> None:
    from mlx_lm import load as mlx_load
    from jepa_lm.exp024_moe_strip_and_cartridges import (
        apply_expert_mask,
        collect_exact_reap_stats,
        install_maskable_moe_wrappers,
        model_weight_nbytes,
    )

    print(f"\n=== EXP-028 PART A: Qwen3-30B-A3B (128 Experts) 5-Domain Skill-Atlas & Specialist Packs ===", flush=True)
    model, tok = mlx_load(args.model_30b_path)
    full_gb = round(model_weight_nbytes(model) / 1e9, 2)
    wrapped = install_maskable_moe_wrappers(model)
    n_experts = int(wrapped[0][1].inner.num_experts)
    non_expert_gb = 1.0  # embed + attn + norms + lm_head (~0.98 GB on Qwen3-30B 4-bit)
    expert_bank_gb = full_gb - non_expert_gb

    def _est_gb(k_mean: float) -> float:
        return round(non_expert_gb + expert_bank_gb * (k_mean / float(n_experts)), 2)

    # Load 5-domain calibration & eval benchmarks
    cals = build_5domain_calibration_sets(Path(args.math_cache_dir) / "gsm8k_train.json")
    _, facts_core_60, facts_lt_60, _ = build_extended_world_knowledge_suite()
    _, gsm_test, math_test = load_math_benchmarks_from_json(
        args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=args.gsm_limit, math_limit=args.math_limit
    )
    code_bench_40 = build_extended_python_coding_bench_40()
    tool_bench_20 = build_tool_use_bench()
    prose_eval_40 = build_heldout_prose_eval_40()
    synth_bench = build_full_synthetic_bench(seed=42)

    # Part A0: 5-domain exact REAP calibration
    npz_path = out_path / "reap_5domain_qwen3_30b.npz"
    if npz_path.exists():
        npz = np.load(npz_path)
        eff_scores = {d: npz[f"eff_{d}"] for d in DOMAINS_5}
        eff_unified = npz["eff_unified"]
    else:
        t0 = time.perf_counter()
        eff_scores = {}
        raw_reap = {}
        raw_freq = {}
        for d in DOMAINS_5:
            r, f = collect_exact_reap_stats(model, wrapped, tok, cals[d], max_seq_len=256)
            raw_reap[d], raw_freq[d] = r, f
            eff_scores[d] = (r * (f > 0).astype(np.float32)).astype(np.float32)
            print(f"  Calibrated [{d:11s}] active_experts_mean={float((f > 0).sum(axis=1).mean()):5.1f}/{n_experts}", flush=True)
        # Unified multi-task REAP calibrated on all 200 balanced 5-domain texts!
        all_200 = [txt for d in DOMAINS_5 for txt in cals[d]]
        r_u, f_u = collect_exact_reap_stats(model, wrapped, tok, all_200, max_seq_len=256)
        eff_unified = (r_u * (f_u > 0).astype(np.float32)).astype(np.float32)
        np.savez(
            npz_path,
            eff_unified=eff_unified,
            **{f"eff_{d}": eff_scores[d] for d in DOMAINS_5},
            **{f"freq_{d}": raw_freq[d] for d in DOMAINS_5},
        )
        print(f"  5-Domain REAP calibration finished in {time.perf_counter()-t0:.1f}s!", flush=True)

    atlas = analyze_5way_skill_atlas(eff_scores, keep_ratios=(0.50, 0.375, 0.25, 0.1875, 0.125))
    q3_sec = summary.setdefault("qwen3_30b_128exp", {})
    q3_sec["full_gb"] = full_gb
    q3_sec["skill_atlas_venn"] = atlas
    summary_file.write_text(json.dumps(summary, indent=2))
    r25 = atlas["by_ratio"]["keep_25.0pct"]
    print(
        f"  [Qwen3-30B Venn @25% (32/128)] Universal(5/5)={r25['mean_universal_all5_experts']}/32 ({r25['mean_universal_all5_pct_of_pack']}%) | "
        f"Shared(>=4)={r25['mean_shared_4plus_experts']}/32 | Union(all5)={r25['mean_union_all5_experts']}/128 ({r25['mean_union_all5_pct_of_model']}%) | "
        f"Depth(E/M/L)={r25['layer_depth_profile_universal_all5']}",
        flush=True,
    )

    # Part A1: Untouched full 128/128 reference across ALL 5 domains
    if "untouched_128" not in q3_sec:
        apply_expert_mask(wrapped, None)
        ev = eval_domains_qwen3(
            model, tok, DOMAINS_5, gsm_test, math_test, code_bench_40, tool_bench_20, facts_core_60, facts_lt_60, prose_eval_40, synth_bench, batch_size=args.batch_size
        )
        ev["est_gb"] = full_gb
        q3_sec["untouched_128"] = ev
        summary_file.write_text(json.dumps(summary, indent=2))
        print(
            f"  [Untouched 128/128 ({full_gb} GB)] GSM8K={100*ev['gsm8k_acc']:.1f}% MATH500={100*ev['math500_acc']:.1f}% | "
            f"Code40={100*ev['code_40_pass1']:.1f}% (Core25={100*ev['code_core25_pass1']:.0f}%, Hard15={100*ev['code_hard15_pass1']:.0f}%) | "
            f"Tool={100*ev['tool_20_acc']:.1f}% | Facts={100*ev['facts_120_acc']:.1f}% | ProsePPL={ev['prose_ppl']}",
            flush=True,
        )

    # Part A2: Unified Multi-Task vs Single-Task Specialist Packs across 64, 48, 32, 24, 16 experts!
    sweep = q3_sec.setdefault("size_sweep", {})
    for k_keep in (64, 48, 32, 24, 16):
        k_key = f"k_{k_keep}_of_{n_experts}"
        prune_r = 1.0 - (k_keep / float(n_experts))
        gb = _est_gb(k_keep)
        bucket = sweep.setdefault(k_key, {"kept_experts": k_keep, "est_gb": gb, "unified": {}, "specialists": {}})

        # Unified multi-task core evaluated on ALL 5 domains
        if not bucket["unified"]:
            apply_expert_mask(wrapped, select_kept_experts(eff_unified, prune_ratio=prune_r, min_keep=8))
            bucket["unified"] = eval_domains_qwen3(
                model, tok, DOMAINS_5, gsm_test, math_test, code_bench_40, tool_bench_20, facts_core_60, facts_lt_60, prose_eval_40, synth_bench, batch_size=args.batch_size
            )
            summary_file.write_text(json.dumps(summary, indent=2))
            u = bucket["unified"]
            print(
                f"  [Unified   {k_keep:2d}/128 ({gb:4.1f} GB)] GSM8K={100*u['gsm8k_acc']:5.1f}% MATH500={100*u['math500_acc']:5.1f}% | "
                f"Code40={100*u['code_40_pass1']:5.1f}% | Tool={100*u['tool_20_acc']:5.1f}% | Facts={100*u['facts_120_acc']:5.1f}% | ProsePPL={u['prose_ppl']}",
                flush=True,
            )

        # Each Single-Task Specialist Pack on its Home Domain (and at k=32, ALL 5 domains for the 5x5 Diagonal Transfer Matrix!)
        for d in DOMAINS_5:
            if d in bucket["specialists"]:
                continue
            kept_d = select_kept_experts(eff_scores[d], prune_ratio=prune_r, min_keep=8)
            apply_expert_mask(wrapped, kept_d)
            eval_doms = DOMAINS_5 if k_keep == 32 else (d,)
            res_d = eval_domains_qwen3(
                model, tok, eval_doms, gsm_test, math_test, code_bench_40, tool_bench_20, facts_core_60, facts_lt_60, prose_eval_40, synth_bench, batch_size=args.batch_size
            )
            bucket["specialists"][d] = res_d
            summary_file.write_text(json.dumps(summary, indent=2))
            if d == "math":
                hl = f"GSM8K={100*res_d['gsm8k_acc']:5.1f}% MATH500={100*res_d['math500_acc']:5.1f}%"
            elif d == "code":
                hl = f"Code40={100*res_d['code_40_pass1']:5.1f}% (Core25={100*res_d['code_core25_pass1']:.0f}%, Hard15={100*res_d['code_hard15_pass1']:.0f}%)"
            elif d == "tool_use":
                hl = f"Tool20={100*res_d['tool_20_acc']:5.1f}%"
            elif d == "world_facts":
                hl = f"Facts120={100*res_d['facts_120_acc']:5.1f}% (C={100*res_d['facts_core_60_acc']:.0f}%, LT={100*res_d['facts_longtail_60_acc']:.0f}%)"
            else:
                hl = f"ProsePPL={res_d['prose_ppl']} Copy={100*res_d['exact_copy_acc']:.0f}% MQAR={100*res_d['mqar_acc']:.0f}%"
            print(f"  [Spec-{d:11s} {k_keep:2d}/128 ({gb:4.1f} GB)] {hl}", flush=True)

    # Part A3: Zero-Shot Dual-Pack Composition (`Union` of two 32/128 Specialist Packs!)
    comp = q3_sec.setdefault("pack_composition_unions_from_32", {})
    kept_32 = {d: select_kept_experts(eff_scores[d], prune_ratio=0.75, min_keep=8) for d in DOMAINS_5}
    for pair_name, da, db in (
        ("math_plus_code", "math", "code"),
        ("math_plus_world_facts", "math", "world_facts"),
        ("code_plus_tool_use", "code", "tool_use"),
    ):
        if pair_name in comp:
            continue
        union_idx, mean_k = compute_union_expert_sets(kept_32[da], kept_32[db])
        apply_expert_mask(wrapped, union_idx)  # type: ignore[arg-type]
        ev = eval_domains_qwen3(
            model, tok, (da, db, "prose"), gsm_test, math_test, code_bench_40, tool_bench_20, facts_core_60, facts_lt_60, prose_eval_40, synth_bench, batch_size=args.batch_size
        )
        ev["mean_union_experts"] = mean_k
        ev["est_gb"] = _est_gb(mean_k)
        comp[pair_name] = ev
        summary_file.write_text(json.dumps(summary, indent=2))
        print(f"  [Union {pair_name:22s} | {mean_k:4.1f}/128 ({ev['est_gb']} GB)] {ev}", flush=True)

    # Free main eval model before physical NVMe delta-swap benchmark
    del model, wrapped
    mx.clear_cache()
    gc.collect()

    # Part A4: Live Physical NVMe Delta-Swap Benchmark & Exact Logit Parity!
    if "nvme_delta_swap_benchmark" not in q3_sec:
        print("\n--- Part A4: Real NVMe SSD Delta-Swap Latency & Exact Parity Benchmark (Qwen3-30B @32/128) ---", flush=True)
        swap_res = benchmark_live_nvme_delta_swap_qwen3(
            args.model_30b_path, tok, kept_32, out_path / "nvme_packs", cleanup_packs=not args.keep_nvme_packs
        )
        q3_sec["nvme_delta_swap_benchmark"] = swap_res
        summary_file.write_text(json.dumps(summary, indent=2))
        print(
            f"  NVMe Delta-Swap: Spine={swap_res['mean_spine_experts']} exp ({swap_res['spine_experts_gb']} GB pinned) | "
            f"Deltas={swap_res['delta_pack_gb_by_domain']} GB | Mean swap={swap_res['mean_total_swap_ms']} ms | "
            f"Parity={swap_res['live_parity_by_domain']}",
            flush=True,
        )


def run_qwen4_part_b(args: argparse.Namespace, summary: dict[str, Any], summary_file: Path, out_path: Path) -> None:
    from jepa_lm.exp027_qwen4_ple_reap_cartridges import (
        PLEController,
        apply_qwen4_expert_mask,
        audit_qwen4_component_bytes,
        calibrate_ple_mean_and_reap,
        estimate_text_core_gb,
        install_qwen4_moe_wrappers,
        load_qwen4_model,
    )

    print(f"\n=== EXP-028 PART B (Unknown #3): Qwen4-35B-A3B (256 Experts) 5-Domain Skill-Atlas & Single-Task Packs ===", flush=True)
    anatomy = audit_qwen4_component_bytes(args.model_qwen4_path)
    model, tok, ple_mode = load_qwen4_model(args.model_qwen4_path, ple_mode="mmap")
    lm = model.language_model
    ple_ctrl = PLEController(lm)
    ple_ctrl.set_mode("on")
    wrapped = install_qwen4_moe_wrappers(lm)
    n_experts = wrapped[0].num_experts  # 256

    cals = build_5domain_calibration_sets(Path(args.math_cache_dir) / "gsm8k_train.json")
    _, facts_core_60, facts_lt_60, _ = build_extended_world_knowledge_suite()
    _, gsm_test, math_test = load_math_benchmarks_from_json(
        args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=args.gsm_limit, math_limit=args.math_limit
    )
    code_bench_40 = build_extended_python_coding_bench_40()
    tool_bench_20 = build_tool_use_bench()
    prose_eval_40 = build_heldout_prose_eval_40()
    synth_bench = build_full_synthetic_bench(seed=42)

    npz_path = out_path / "reap_5domain_qwen4_35b.npz"
    if npz_path.exists():
        npz = np.load(npz_path)
        eff_scores = {d: npz[f"eff_{d}"] for d in DOMAINS_5}
        eff_unified = npz["eff_unified"]
    else:
        t0 = time.perf_counter()
        eff_scores = {}
        for d in DOMAINS_5:
            r, f, _, _ = calibrate_ple_mean_and_reap(lm, tok, wrapped, ple_ctrl, cals[d], ple_mode="on", max_seq_len=256)
            eff_scores[d] = (r * (f > 0).astype(np.float32)).astype(np.float32)
            print(f"  Calibrated Qwen4 [{d:11s}] active_experts_mean={float((f > 0).sum(axis=1).mean()):5.1f}/{n_experts}", flush=True)
        all_200 = [txt for d in DOMAINS_5 for txt in cals[d]]
        r_u, f_u, _, _ = calibrate_ple_mean_and_reap(lm, tok, wrapped, ple_ctrl, all_200, ple_mode="on", max_seq_len=256)
        eff_unified = (r_u * (f_u > 0).astype(np.float32)).astype(np.float32)
        np.savez(npz_path, eff_unified=eff_unified, **{f"eff_{d}": eff_scores[d] for d in DOMAINS_5})
        print(f"  Qwen4 5-Domain REAP calibration finished in {time.perf_counter()-t0:.1f}s!", flush=True)

    atlas = analyze_5way_skill_atlas(eff_scores, keep_ratios=(0.50, 0.375, 0.25, 0.1875))
    q4_sec = summary.setdefault("qwen4_35b_256exp", {})
    q4_sec["ple_mode"] = ple_mode
    q4_sec["skill_atlas_venn"] = atlas
    summary_file.write_text(json.dumps(summary, indent=2))
    r25 = atlas["by_ratio"]["keep_25.0pct"]
    print(
        f"  [Qwen4-35B Venn @25% (64/256)] Universal(5/5)={r25['mean_universal_all5_experts']}/64 ({r25['mean_universal_all5_pct_of_pack']}%) | "
        f"Shared(>=4)={r25['mean_shared_4plus_experts']}/64 | Union(all5)={r25['mean_union_all5_experts']}/256 ({r25['mean_union_all5_pct_of_model']}%) | "
        f"Depth(E/M/L)={r25['layer_depth_profile_universal_all5']}",
        flush=True,
    )

    # Untouched 256/256 on extended 40-problem coding & 40 prose PPL (plus math/tool/facts)
    if "untouched_256" not in q4_sec:
        ple_ctrl.set_mode("on")
        apply_qwen4_expert_mask(wrapped, None)
        ev = eval_domains_qwen4(
            lm, tok, DOMAINS_5, gsm_test, math_test, code_bench_40, tool_bench_20, facts_core_60, facts_lt_60, prose_eval_40, synth_bench, batch_size=args.qwen4_batch_size
        )
        ev["active_ram_gb"] = estimate_text_core_gb(anatomy, ple_on=False, kept_experts=256)
        q4_sec["untouched_256"] = ev
        summary_file.write_text(json.dumps(summary, indent=2))
        print(
            f"  [Qwen4 Untouched 256/256 ({ev['active_ram_gb']} GB RAM)] GSM8K={100*ev['gsm8k_acc']:.1f}% MATH500={100*ev['math500_acc']:.1f}% | "
            f"Code40={100*ev['code_40_pass1']:.1f}% (Core25={100*ev['code_core25_pass1']:.0f}%, Hard15={100*ev['code_hard15_pass1']:.0f}%) | "
            f"Tool={100*ev['tool_20_acc']:.1f}% | Facts={100*ev['facts_120_acc']:.1f}% | ProsePPL={ev['prose_ppl']}",
            flush=True,
        )

    # Critical test on Qwen4: Can Single-Task Specialist Packs at 37.5% (96/256, 16.1 GB RAM) & 25% (64/256, 11.7 GB RAM)
    # break through the Unified 64/256 cliff we observed in EXP-027?!
    sweep = q4_sec.setdefault("size_sweep", {})
    for k_keep in (96, 64, 48):
        k_key = f"k_{k_keep}_of_{n_experts}"
        prune_r = 1.0 - (k_keep / float(n_experts))
        ram_gb = estimate_text_core_gb(anatomy, ple_on=False, kept_experts=k_keep)
        bucket = sweep.setdefault(k_key, {"kept_experts": k_keep, "mmap_active_ram_gb": ram_gb, "unified": {}, "specialists": {}})

        if not bucket["unified"]:
            apply_qwen4_expert_mask(wrapped, select_kept_experts(eff_unified, prune_ratio=prune_r, min_keep=8))
            bucket["unified"] = eval_domains_qwen4(
                lm, tok, DOMAINS_5, gsm_test, math_test, code_bench_40, tool_bench_20, facts_core_60, facts_lt_60, prose_eval_40, synth_bench, batch_size=args.qwen4_batch_size
            )
            summary_file.write_text(json.dumps(summary, indent=2))
            u = bucket["unified"]
            print(
                f"  [Q4 Unified {k_keep:3d}/256 ({ram_gb:4.1f} GB RAM)] GSM8K={100*u['gsm8k_acc']:5.1f}% MATH500={100*u['math500_acc']:5.1f}% | "
                f"Code40={100*u['code_40_pass1']:5.1f}% | Tool={100*u['tool_20_acc']:5.1f}% | Facts={100*u['facts_120_acc']:5.1f}% | ProsePPL={u['prose_ppl']}",
                flush=True,
            )

        for d in DOMAINS_5:
            if d in bucket["specialists"]:
                continue
            apply_qwen4_expert_mask(wrapped, select_kept_experts(eff_scores[d], prune_ratio=prune_r, min_keep=8))
            res_d = eval_domains_qwen4(
                lm, tok, (d,), gsm_test, math_test, code_bench_40, tool_bench_20, facts_core_60, facts_lt_60, prose_eval_40, synth_bench, batch_size=args.qwen4_batch_size
            )
            bucket["specialists"][d] = res_d
            summary_file.write_text(json.dumps(summary, indent=2))
            if d == "math":
                hl = f"GSM8K={100*res_d['gsm8k_acc']:5.1f}% MATH500={100*res_d['math500_acc']:5.1f}%"
            elif d == "code":
                hl = f"Code40={100*res_d['code_40_pass1']:5.1f}% (Core25={100*res_d['code_core25_pass1']:.0f}%, Hard15={100*res_d['code_hard15_pass1']:.0f}%)"
            elif d == "tool_use":
                hl = f"Tool20={100*res_d['tool_20_acc']:5.1f}%"
            elif d == "world_facts":
                hl = f"Facts120={100*res_d['facts_120_acc']:5.1f}%"
            else:
                hl = f"ProsePPL={res_d['prose_ppl']} Copy={100*res_d['exact_copy_acc']:.0f}% MQAR={100*res_d['mqar_acc']:.0f}%"
            print(f"  [Q4 Spec-{d:11s} {k_keep:3d}/256 ({ram_gb:4.1f} GB RAM)] {hl}", flush=True)


def _compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U AUROC (1.0 = perfect separation of OOD from in-domain)."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos_scores) * len(neg_scores)), 4)


def run_ghost_router_ooc_test_qwen3(
    args: argparse.Namespace, summary: dict[str, Any], summary_file: Path, out_path: Path
) -> None:
    """Test Alex's ~12 MB Ghost Router Out-of-Core Probability Mass (OOC-Mass) as a prefill-only cloud escalation sensor!"""
    from mlx_lm import load as mlx_load
    from mlx_lm.models.base import create_attention_mask
    from jepa_lm.exp024_moe_strip_and_cartridges import format_chat_ids

    print("\n=== EXP-028 PART C: Ghost Router Out-of-Core Mass (OOC-Mass) Cloud-Escalation Sensor ===", flush=True)
    model, tok = mlx_load(args.model_30b_path)
    npz = np.load(out_path / "reap_5domain_qwen3_30b.npz")
    eff_scores = {d: npz[f"eff_{d}"] for d in DOMAINS_5}

    # Build 20 held-out test prompts per domain (100 prompts total, ZERO calibration overlap!)
    _, facts_core_60, _, _ = build_extended_world_knowledge_suite()
    _, gsm_test, _ = load_math_benchmarks_from_json(args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=20, math_limit=1)
    code_bench = build_extended_python_coding_bench_40()[:20]
    tool_bench = build_tool_use_bench()[:20]
    prose_eval = build_heldout_prose_eval_40()[:20]

    eval_prompts: dict[str, list[list[int]]] = {
        "math": [format_chat_ids(tok, p["question"]) for p in gsm_test],
        "code": [format_chat_ids(tok, c["prompt"], CODE_SYS) for c in code_bench],
        "tool_use": [format_chat_ids(tok, t["prompt"], TOOL_CATALOG_SYSTEM) for t in tool_bench],
        "world_facts": [tok.encode(f["prompt"]) for f in facts_core_60[:20]],
        "prose": [tok.encode(p) for p in prose_eval],
    }

    # Measure router weight footprint (`gate` across all 48 layers)
    router_bytes = 0
    for layer in model.model.layers:
        if hasattr(layer.mlp, "gate"):
            for attr in ("weight", "scales", "biases"):
                v = getattr(layer.mlp.gate, attr, None)
                if v is not None:
                    router_bytes += int(v.nbytes)

    # Evaluate OOC-Mass (fraction of top-8 Ghost Router probability wanting DELETED experts) strictly on the
    # REAL LOCAL CARVED FORWARD PASS (zero cloud-oracle leakage: switch_mlp ONLY runs local kept experts!).
    n_layers = len(model.model.layers)
    n_exp = int(model.model.layers[0].mlp.num_experts)
    ooc_report: dict[str, Any] = {
        "ghost_router_mb": round(router_bytes / 1e6, 2),
        "strict_local_carved_forward": True,
        "by_pack_size": {},
    }
    t0 = time.perf_counter()
    for k_keep in (48, 32):
        prune_r = 1.0 - (k_keep / float(n_exp))
        by_dom: dict[str, Any] = {}
        aurocs_all, aurocs_mid = [], []
        for home_d in DOMAINS_5:
            kept = select_kept_experts(eff_scores[home_d], prune_ratio=prune_r, min_keep=8)
            keep_masks_mx = []
            deleted_masks_mx = []
            for li in range(n_layers):
                km = np.full((n_exp,), -1e9, dtype=np.float32)
                km[kept[li]] = 0.0
                keep_masks_mx.append(mx.array(km))
                dm = np.ones((n_exp,), dtype=np.float32)
                dm[kept[li]] = 0.0
                deleted_masks_mx.append(mx.array(dm))

            def _measure_domain_ooc(prompts: list[list[int]]) -> tuple[list[float], list[float]]:
                scores_all, scores_mid = [], []
                for ids in prompts:
                    h = model.model.embed_tokens(mx.array([ids], dtype=mx.int32))
                    mask = create_attention_mask(h, None)
                    layer_oocs = []
                    for li, layer in enumerate(model.model.layers):
                        r = layer.self_attn(layer.input_layernorm(h), mask, None)
                        h_mid = h + r
                        h_ln = layer.post_attention_layernorm(h_mid)
                        m = layer.mlp
                        raw_logits = m.gate(h_ln)  # Full 128-expert Ghost Router (~7-12 MB total!)
                        # 1. Ghost Router OOC-Mass (fraction of full top-8 probability wanting DELETED experts!)
                        full_p = mx.softmax(raw_logits, axis=-1, precise=True)
                        k = m.top_k
                        f_inds = mx.argpartition(full_p, kth=-k, axis=-1)[..., -k:]
                        f_sc = mx.take_along_axis(full_p, f_inds, axis=-1)
                        if m.norm_topk_prob:
                            f_sc = f_sc / mx.sum(f_sc, axis=-1, keepdims=True)
                        is_del = mx.take(deleted_masks_mx[li], f_inds, axis=0)
                        ooc_l = mx.mean(mx.sum(f_sc * is_del, axis=-1))
                        layer_oocs.append(ooc_l)
                        # 2. Local carved execution: ONLY local kept experts run in switch_mlp!
                        loc_p = mx.softmax(raw_logits + keep_masks_mx[li].astype(raw_logits.dtype), axis=-1, precise=True)
                        l_inds = mx.argpartition(loc_p, kth=-k, axis=-1)[..., -k:]
                        l_sc = mx.take_along_axis(loc_p, l_inds, axis=-1)
                        if m.norm_topk_prob:
                            l_sc = l_sc / mx.sum(l_sc, axis=-1, keepdims=True)
                        y = (m.switch_mlp(h_ln, l_inds) * l_sc[..., None]).sum(axis=-2).astype(h_ln.dtype)
                        h = h_mid + y
                    ooc_vec = mx.stack(layer_oocs)
                    mx.eval(ooc_vec)
                    arr = np.array(ooc_vec, dtype=np.float32)
                    scores_all.append(float(arr.mean()))
                    scores_mid.append(float(arr[12:36].mean()))
                return scores_all, scores_mid

            in_all, in_mid = _measure_domain_ooc(eval_prompts[home_d])
            ood_all, ood_mid = [], []
            per_ood_mean: dict[str, float] = {}
            for other_d in DOMAINS_5:
                if other_d == home_d:
                    continue
                s_all, s_mid = _measure_domain_ooc(eval_prompts[other_d])
                ood_all.extend(s_all)
                ood_mid.extend(s_mid)
                per_ood_mean[other_d] = round(float(np.mean(s_all)), 4)

            auroc_a = _compute_auroc(ood_all, in_all)
            auroc_m = _compute_auroc(ood_mid, in_mid)
            aurocs_all.append(auroc_a)
            aurocs_mid.append(auroc_m)
            by_dom[home_d] = {
                "in_domain_ooc_mass_mean": round(float(np.mean(in_all)), 4),
                "ood_ooc_mass_mean": round(float(np.mean(ood_all)), 4),
                "ood_by_domain": per_ood_mean,
                "auroc_all_layers": auroc_a,
                "auroc_mid_layers_L12_35": auroc_m,
            }
            mx.clear_cache()
        ooc_report["by_pack_size"][f"k_{k_keep}_of_{n_exp}"] = {
            "mean_auroc_all_layers": round(float(np.mean(aurocs_all)), 4),
            "mean_auroc_mid_layers_L12_35": round(float(np.mean(aurocs_mid)), 4),
            "by_home_pack": by_dom,
        }
        print(
            f"  [Ghost Router ({ooc_report['ghost_router_mb']} MB, strict local carved fwd) @ {k_keep}/{n_exp}] "
            f"Mean OOD AUROC (all layers)={np.mean(aurocs_all):.4f} | (mid L12-35)={np.mean(aurocs_mid):.4f}",
            flush=True,
        )
        for hd, info in by_dom.items():
            print(
                f"    Pack={hd:11s}: in_OOC={100*info['in_domain_ooc_mass_mean']:5.1f}% vs ood_OOC={100*info['ood_ooc_mass_mean']:5.1f}% "
                f"| AUROC(all)={info['auroc_all_layers']:.4f} AUROC(mid)={info['auroc_mid_layers_L12_35']:.4f}",
                flush=True,
            )

    ooc_report["prefill_probe_sec"] = round(time.perf_counter() - t0, 1)
    summary["ghost_router_ooc_detector"] = ooc_report
    summary_file.write_text(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-028: 5-Domain MoE Skill-Atlas, Single-Task Specialist Packs & NVMe Delta-Swap.")
    p.add_argument("--mode", choices=["run_qwen3", "run_qwen4", "test_ghost_router", "run_all"], required=True)
    p.add_argument("--model-30b-path", type=str, default="")
    p.add_argument("--model-qwen4-path", type=str, default="")
    p.add_argument("--math-cache-dir", type=str, default="runs/exp024_moe_strip_cartridges")
    p.add_argument("--out-dir", type=str, default="runs/exp028_modular_moe")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--qwen4-batch-size", type=int, default=8)
    p.add_argument("--gsm-limit", type=int, default=40)
    p.add_argument("--math-limit", type=int, default=40)
    p.add_argument("--keep-nvme-packs", action="store_true")
    args = p.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "exp028_summary.json"
    summary: dict[str, Any] = json.loads(summary_file.read_text()) if summary_file.exists() else {}

    if args.mode in ("run_qwen3", "run_all"):
        if not args.model_30b_path:
            raise ValueError("--model-30b-path is required for run_qwen3 / run_all")
        run_qwen3_part_a(args, summary, summary_file, out_path)

    if args.mode in ("run_qwen4", "run_all"):
        if not args.model_qwen4_path:
            raise ValueError("--model-qwen4-path is required for run_qwen4 / run_all")
        run_qwen4_part_b(args, summary, summary_file, out_path)

    if args.mode in ("test_ghost_router", "run_all"):
        if not args.model_30b_path:
            raise ValueError("--model-30b-path is required for test_ghost_router / run_all")
        run_ghost_router_ooc_test_qwen3(args, summary, summary_file, out_path)

    print(f"\nEXP-028 ({args.mode}) COMPLETE! Summary saved to {summary_file}", flush=True)


if __name__ == "__main__":
    main()
