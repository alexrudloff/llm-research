"""EXP-029: Strict Same-Format Ghost-Router Cloud-Escalation Crucible & Usage-Trace Self-Pruning MoE Simulation.

Ruthlessly eliminates prompt-template confounders from EXP-028 Part C:
  Every single prompt across all 6 domains (`python`, `rust`, `math`, `history`, `chemistry`, `spanish`)
  uses the EXACT SAME 1-line chat template (`SAME_FORMAT_SYS = "Answer concisely and accurately."`).

Parts:
  Part 1 (`run_qwen3` — Qwen3-30B-A3B, 128 experts):
    - 6-Domain Strict Same-Format Ghost-Router Crucible (`13.37 MB` full router on strictly carved local forward pass):
      Tests subtle same-format pairs (`python` vs `rust_code` [identical 20 algorithms in Rust!], `history` vs `chemistry`,
      `english` vs `spanish`, `math`) and races Ghost-Router `OOC-Mass` (all layers & mid layers) directly against
      non-Ghost `First-Token Logit Entropy`!
  Part 2 (`run_qwen3` — Live Cloud-to-Local Escalation Pareto Curve & Week-2 Self-Growing Rust Delta Pack):
    - Carves a realistic Week-1 personalized `Python + Math` developer local core (`48/128 = 7.1 GB` and `32/128 = 5.0 GB`)
      strictly from a `48 KB` REAP heatmap (zero prompt text stored!).
    - Evaluates all `120` held-out prompts (20 Python exec pass@1 + 20 GSM8K + 20 Rust + 20 History + 20 Chemistry + 20 Spanish)
      on BOTH Cloud Full (`17.2 GB`) and Personalized Local Core, comparing live Accuracy vs % Local Traffic for:
      `Ghost Router OOC-Mass (Mid)` vs `Ghost Router OOC-Mass (All)` vs `First-Token Logit Entropy` vs `Random`!
    - Simulates Week-2 Rust Drift: extracts a tiny `~1.5 GB` (`+12` experts/layer) Rust Delta Pack strictly from escalated
      Rust cloud traces, splices it into the local core, and measures Rust accuracy jump, Python/Math retention, and
      Rust `OOC-Mass` drop (proving future Rust queries now stay local!).
  Part 3 (`run_qwen4` — Qwen4-35B-A3B, 256 experts):
    - Cross-architecture verification of the strict same-format 6-domain Ghost Router (`OOC-Mass` vs `First-Token Entropy`)
      on `256`-expert `Qwen4-35B-A3B` (`96/256` & `64/256`, `PLE=ON` disk-`mmap`)!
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
import numpy as np

from jepa_lm.exp024_benchmarks import answers_match, extract_final_answer, select_kept_experts
from jepa_lm.exp025_frontier_bench import verify_python_solution
from jepa_lm.exp029_same_format_bench import (
    DOMAINS_6,
    SAME_FORMAT_SYS,
    build_same_format_6domain_suite,
    compute_escalation_pareto_curve,
    match_short_qa_answer,
)


def _auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def _first_token_entropy_from_logits(logits_1d: mx.array) -> float:
    """Exact Shannon entropy H(p) of next-token distribution at final prompt position (in nats)."""
    lf = logits_1d.astype(mx.float32)
    lse = mx.logsumexp(lf, axis=-1)
    logp = lf - lse
    p = mx.exp(logp)
    ent = -mx.sum(p * logp)
    return float(ent.item())


# =============================================================================
# 1. Qwen3-30B-A3B Strict Local Carved Forward: Prefill Ghost OOC-Mass + First-Token Entropy
# =============================================================================


def probe_qwen3_ghost_and_entropy(
    model: Any,
    kept_indices: list[np.ndarray] | np.ndarray,
    prompts_ids: list[list[int]],
) -> list[dict[str, float]]:
    """Run strictly carved local Qwen3 forward pass on each prompt; return OOC-Mass (all/mid/max) & First-Token Entropy."""
    from mlx_lm.models.base import create_attention_mask
    from jepa_lm.exp024_moe_strip_and_cartridges import _project_logits

    n_layers = len(model.model.layers)
    n_exp = int(model.model.layers[0].mlp.num_experts)
    keep_masks_mx: list[mx.array] = []
    del_masks_mx: list[mx.array] = []
    for li in range(n_layers):
        km = np.full((n_exp,), -1e9, dtype=np.float32)
        km[kept_indices[li]] = 0.0
        keep_masks_mx.append(mx.array(km))
        dm = np.ones((n_exp,), dtype=np.float32)
        dm[kept_indices[li]] = 0.0
        del_masks_mx.append(mx.array(dm))

    results: list[dict[str, float]] = []
    for ids in prompts_ids:
        h = model.model.embed_tokens(mx.array([ids], dtype=mx.int32))
        mask = create_attention_mask(h, None)
        layer_oocs = []
        for li, layer in enumerate(model.model.layers):
            r = layer.self_attn(layer.input_layernorm(h), mask, None)
            h_mid = h + r
            h_ln = layer.post_attention_layernorm(h_mid)
            m = layer.mlp
            raw_logits = m.gate(h_ln)

            # 1. Ghost Router OOC-Mass (fraction of full unpruned top-8 prob mass wanting DELETED experts!)
            full_p = mx.softmax(raw_logits, axis=-1, precise=True)
            k = m.top_k
            f_inds = mx.argpartition(full_p, kth=-k, axis=-1)[..., -k:]
            f_sc = mx.take_along_axis(full_p, f_inds, axis=-1)
            if m.norm_topk_prob:
                f_sc = f_sc / mx.sum(f_sc, axis=-1, keepdims=True)
            is_del = mx.take(del_masks_mx[li], f_inds, axis=0)
            # Average over content tokens (skip identical system prefix tokens if prompt is long enough? Keep full prompt
            # AND also record suffix-half OOC so identical system prefix dilution is explicitly measured!)
            tok_ooc = mx.sum(f_sc * is_del, axis=-1)[0]  # (T,)
            layer_oocs.append(tok_ooc)

            # 2. Strictly local carved MoE execution (ONLY local kept experts run!)
            loc_p = mx.softmax(raw_logits + keep_masks_mx[li].astype(raw_logits.dtype), axis=-1, precise=True)
            l_inds = mx.argpartition(loc_p, kth=-k, axis=-1)[..., -k:]
            l_sc = mx.take_along_axis(loc_p, l_inds, axis=-1)
            if m.norm_topk_prob:
                l_sc = l_sc / mx.sum(l_sc, axis=-1, keepdims=True)
            y = (m.switch_mlp(h_ln, l_inds) * l_sc[..., None]).sum(axis=-2).astype(h_ln.dtype)
            h = h_mid + y

        h_final = model.model.norm(h[:, -1:, :])
        last_logits = _project_logits(model, h_final)[0, 0, :]
        ooc_mat = mx.stack(layer_oocs, axis=0)  # (L, T)
        mx.eval(ooc_mat, last_logits)
        arr = np.array(ooc_mat, dtype=np.float32)
        t_len = arr.shape[1]
        # User-turn tokens start right after the fixed ~12-token system header!
        u_start = min(12, max(0, t_len - 4))
        arr_user = arr[:, u_start:]

        ent = _first_token_entropy_from_logits(last_logits)
        results.append({
            "ooc_all": round(float(arr.mean()), 5),
            "ooc_mid": round(float(arr[12:36].mean()), 5),
            "ooc_user_all": round(float(arr_user.mean()), 5),
            "ooc_user_mid": round(float(arr_user[12:36].mean()), 5),
            "first_tok_entropy": round(ent, 5),
        })
    mx.clear_cache()
    return results


def _grade_120_live_workload_qwen3(
    model: Any,
    tokenizer: Any,
    suite: dict[str, Any],
    batch_size: int = 16,
) -> dict[str, list[int]]:
    """Grade all 120 held-out same-format prompts across all 6 domains on Qwen3-30B."""
    from jepa_lm.exp024_moe_strip_and_cartridges import format_chat_ids, greedy_generate_batched

    ev = suite["eval"]
    sys_p = suite["system_prompt"]
    grades: dict[str, list[int]] = {}

    # 1. Python (20 executable subprocess pass@1!)
    py_p = [format_chat_ids(tokenizer, f"{c['prompt']} Put the final function inside a ```python block.", sys_p) for c in ev["python"]]
    py_t, _ = greedy_generate_batched(model, tokenizer, py_p, max_tokens=512, batch_size=batch_size)
    grades["python"] = [int(verify_python_solution(t, c["tests"])) for t, c in zip(py_t, ev["python"])]

    # 2. Math (20 GSM8K exact numeric!)
    m_p = [format_chat_ids(tokenizer, m["prompt"], sys_p) for m in ev["math"]]
    m_t, _ = greedy_generate_batched(model, tokenizer, m_p, max_tokens=512, batch_size=batch_size)
    grades["math"] = [int(answers_match(extract_final_answer(t), m["gold"])) for t, m in zip(m_t, ev["math"])]

    # 3. Rust Q&A, History, Chemistry, Spanish (20 each, concise exact match!)
    for d, key in (("rust", "rust_qa"), ("history", "history"), ("chemistry", "chemistry"), ("spanish", "spanish")):
        qp = [format_chat_ids(tokenizer, it["prompt"], sys_p) for it in ev[key]]
        qt, _ = greedy_generate_batched(model, tokenizer, qp, max_tokens=48, batch_size=batch_size)
        grades[d] = [int(match_short_qa_answer(t, it["gold"])) for t, it in zip(qt, ev[key])]

    mx.clear_cache()
    return grades


def run_qwen3_parts_1_and_2(args: argparse.Namespace, summary: dict[str, Any], summary_file: Path, out_path: Path) -> None:
    from mlx_lm import load as mlx_load
    from jepa_lm.exp024_moe_strip_and_cartridges import (
        apply_expert_mask,
        collect_exact_reap_stats,
        format_chat_ids,
        install_maskable_moe_wrappers,
    )

    print("\n=== EXP-029 PART 1 & 2: Qwen3-30B Strict Same-Format Ghost Router + Self-Pruning Escalation ===", flush=True)
    model, tok = mlx_load(args.model_30b_path)
    n_layers = len(model.model.layers)
    n_exp = int(model.model.layers[0].mlp.num_experts)

    router_bytes = sum(
        int(getattr(layer.mlp.gate, a).nbytes)
        for layer in model.model.layers
        for a in ("weight", "scales", "biases")
        if getattr(layer.mlp.gate, a, None) is not None
    )

    suite = build_same_format_6domain_suite(
        gsm_train_json=Path(args.math_cache_dir) / "gsm8k_train.json",
        gsm_test_json=Path(args.math_cache_dir) / "gsm8k_test.json",
    )
    sys_p = suite["system_prompt"]

    # Format calibration & eval texts using the EXACT SAME 1-line chat template!
    cal_formatted: dict[str, list[str]] = {}
    for d in DOMAINS_6:
        cal_formatted[d] = [
            tok.decode(format_chat_ids(tok, txt, sys_p), skip_special_tokens=False) for txt in suite["calibration"][d]
        ]

    # Collect 48 KB REAP heatmaps per domain (cached to disk)
    npz_path = out_path / "reap_6domain_same_format_qwen3.npz"
    wrapped = install_maskable_moe_wrappers(model)
    if npz_path.exists():
        npz = np.load(npz_path)
        eff_6 = {d: npz[f"eff_{d}"] for d in DOMAINS_6}
        reap_6 = {d: npz[f"reap_{d}"] for d in DOMAINS_6}
        freq_6 = {d: npz[f"freq_{d}"] for d in DOMAINS_6}
        eff_py_math = npz["eff_py_math"]
    else:
        t0 = time.perf_counter()
        eff_6, reap_6, freq_6 = {}, {}, {}
        for d in DOMAINS_6:
            r, f = collect_exact_reap_stats(model, wrapped, tok, cal_formatted[d], max_seq_len=256)
            reap_6[d], freq_6[d] = r, f
            eff_6[d] = (r * (f > 0).astype(np.float32)).astype(np.float32)
            print(f"  Calibrated [{d:10s}] active={float((f > 0).sum(axis=1).mean()):5.1f}/{n_exp}", flush=True)
        # Week-1 Personalized Developer Profile (Python + Math combined 48 KB REAP heatmap!)
        r_pm, f_pm = collect_exact_reap_stats(
            model, wrapped, tok, cal_formatted["python"] + cal_formatted["math"], max_seq_len=256
        )
        eff_py_math = (r_pm * (f_pm > 0).astype(np.float32)).astype(np.float32)
        np.savez(
            npz_path,
            eff_py_math=eff_py_math,
            **{f"eff_{d}": eff_6[d] for d in DOMAINS_6},
            **{f"reap_{d}": reap_6[d] for d in DOMAINS_6},
            **{f"freq_{d}": freq_6[d] for d in DOMAINS_6},
        )
        print(f"  6-Domain same-format calibration finished in {time.perf_counter()-t0:.1f}s!", flush=True)

    # Unwrap for clean Ghost-Router probing (we'll re-wrap when batch-grading!)
    for li, w in wrapped:
        model.model.layers[li].mlp = w.inner

    # Build identical-format prompt ID lists for ALL 6 eval domains + `rust_code` (exact mirror of Python 20!)
    ev = suite["eval"]
    eval_ids: dict[str, list[list[int]]] = {
        "python": [format_chat_ids(tok, f"{c['prompt']} Put the final function inside a ```python block.", sys_p) for c in ev["python"]],
        "rust_code": [format_chat_ids(tok, f"{p} Put the final function inside a ```rust block.", sys_p) for p in ev["rust_code_prompts"]],
        "rust": [format_chat_ids(tok, it["prompt"], sys_p) for it in ev["rust_qa"]],
        "math": [format_chat_ids(tok, it["prompt"], sys_p) for it in ev["math"]],
        "history": [format_chat_ids(tok, it["prompt"], sys_p) for it in ev["history"]],
        "chemistry": [format_chat_ids(tok, it["prompt"], sys_p) for it in ev["chemistry"]],
        "spanish": [format_chat_ids(tok, it["prompt"], sys_p) for it in ev["spanish"]],
    }

    # --- PART 1: Strict Same-Format Pairwise & Overall Ghost Router vs Entropy Crucible ---
    q3_sec = summary.setdefault("qwen3_30b_same_format", {})
    q3_sec["ghost_router_mb"] = round(router_bytes / 1e6, 2)
    q3_sec["heatmap_kb"] = round((n_layers * n_exp * 4 * 2) / 1024.0, 1)

    if "part1_crucible" not in q3_sec:
        print("\n--- Part 1: Strict Same-Format 6-Domain Ghost Router vs First-Token Entropy Crucible ---", flush=True)
        part1: dict[str, Any] = {}
        for k_keep in (48, 32):
            prune_r = 1.0 - (k_keep / float(n_exp))
            k_res: dict[str, Any] = {"by_home_pack": {}, "hard_same_format_pairs": {}}
            aurocs_ooc_all, aurocs_ooc_mid, aurocs_ooc_umid, aurocs_ent = [], [], [], []
            probes_cache: dict[str, dict[str, list[dict[str, float]]]] = {}

            for home_d in DOMAINS_6:
                kept = select_kept_experts(eff_6[home_d], prune_ratio=prune_r, min_keep=8)
                # Evaluate all 7 prompt sets (6 base + rust_code mirror!) on this carved home pack
                probes_cache[home_d] = {
                    tgt_d: probe_qwen3_ghost_and_entropy(model, kept, eval_ids[tgt_d])
                    for tgt_d in (*DOMAINS_6, "rust_code")
                }
                in_p = probes_cache[home_d][home_d]
                ood_p = [x for od in DOMAINS_6 if od != home_d for x in probes_cache[home_d][od]]

                a_all = _auroc([x["ooc_all"] for x in ood_p], [x["ooc_all"] for x in in_p])
                a_mid = _auroc([x["ooc_mid"] for x in ood_p], [x["ooc_mid"] for x in in_p])
                a_umid = _auroc([x["ooc_user_mid"] for x in ood_p], [x["ooc_user_mid"] for x in in_p])
                a_ent = _auroc([x["first_tok_entropy"] for x in ood_p], [x["first_tok_entropy"] for x in in_p])
                aurocs_ooc_all.append(a_all)
                aurocs_ooc_mid.append(a_mid)
                aurocs_ooc_umid.append(a_umid)
                aurocs_ent.append(a_ent)

                k_res["by_home_pack"][home_d] = {
                    "in_ooc_user_mid": round(float(np.mean([x["ooc_user_mid"] for x in in_p])), 4),
                    "ood_ooc_user_mid": round(float(np.mean([x["ooc_user_mid"] for x in ood_p])), 4),
                    "auroc_ooc_all": a_all,
                    "auroc_ooc_mid": a_mid,
                    "auroc_ooc_user_mid": a_umid,
                    "auroc_first_tok_entropy": a_ent,
                }

            # Highlight the 4 HARDEST identical-format pairwise stress tests!
            hard_pairs = [
                ("python_pack_vs_rust_code", "python", "rust_code"),
                ("rust_pack_vs_python_code", "rust", "python"),
                ("history_pack_vs_chemistry", "history", "chemistry"),
                ("chemistry_pack_vs_history", "chemistry", "history"),
                ("history_pack_vs_spanish", "history", "spanish"),
                ("python_pack_vs_math", "python", "math"),
            ]
            for pname, h_d, o_d in hard_pairs:
                in_ref = "rust_code" if (h_d == "rust" and o_d == "python") else h_d
                in_p = probes_cache[h_d][in_ref]
                ood_p = probes_cache[h_d][o_d]
                k_res["hard_same_format_pairs"][pname] = {
                    "in_ooc_user_mid": round(float(np.mean([x["ooc_user_mid"] for x in in_p])), 4),
                    "ood_ooc_user_mid": round(float(np.mean([x["ooc_user_mid"] for x in ood_p])), 4),
                    "auroc_ooc_all": _auroc([x["ooc_all"] for x in ood_p], [x["ooc_all"] for x in in_p]),
                    "auroc_ooc_user_mid": _auroc([x["ooc_user_mid"] for x in ood_p], [x["ooc_user_mid"] for x in in_p]),
                    "auroc_first_tok_entropy": _auroc([x["first_tok_entropy"] for x in ood_p], [x["first_tok_entropy"] for x in in_p]),
                }

            k_res["mean_auroc_ooc_all"] = round(float(np.mean(aurocs_ooc_all)), 4)
            k_res["mean_auroc_ooc_mid"] = round(float(np.mean(aurocs_ooc_mid)), 4)
            k_res["mean_auroc_ooc_user_mid"] = round(float(np.mean(aurocs_ooc_umid)), 4)
            k_res["mean_auroc_first_tok_entropy"] = round(float(np.mean(aurocs_ent)), 4)
            part1[f"k_{k_keep}_of_{n_exp}"] = k_res

            print(
                f"  [Qwen3 Same-Format @{k_keep}/128] Mean AUROC: OOC(all)={k_res['mean_auroc_ooc_all']:.4f} | "
                f"OOC(user-mid)={k_res['mean_auroc_ooc_user_mid']:.4f} vs Entropy={k_res['mean_auroc_first_tok_entropy']:.4f}",
                flush=True,
            )
            for pname, pinfo in k_res["hard_same_format_pairs"].items():
                print(
                    f"    {pname:28s}: in={100*pinfo['in_ooc_user_mid']:4.1f}% vs ood={100*pinfo['ood_ooc_user_mid']:4.1f}% "
                    f"| OOC(user-mid)={pinfo['auroc_ooc_user_mid']:.4f} vs Entropy={pinfo['auroc_first_tok_entropy']:.4f}",
                    flush=True,
                )

        q3_sec["part1_crucible"] = part1
        summary_file.write_text(json.dumps(summary, indent=2))

    # --- PART 2: Live 120-Prompt Cloud-to-Local Escalation Pareto Curve + Week-2 Rust Delta Pack Growth! ---
    if "part2_live_escalation_and_growth" not in q3_sec:
        print("\n--- Part 2: Live 120-Prompt Personalized Core (Python+Math) Cloud Escalation & Week-2 Rust Delta Pack ---", flush=True)
        # 2A. Grade Cloud Full Ceiling (untouched 128/128 = 17.2 GB)
        wrapped = install_maskable_moe_wrappers(model)
        apply_expert_mask(wrapped, None)
        cloud_grades = _grade_120_live_workload_qwen3(model, tok, suite, batch_size=args.batch_size)
        cloud_by_dom = {d: round(float(np.mean(cloud_grades[d])), 4) for d in DOMAINS_6}
        print(f"  [Cloud 128/128 (17.2 GB)] {cloud_by_dom} | Overall={np.mean(list(cloud_by_dom.values())):.4f}", flush=True)

        part2: dict[str, Any] = {"cloud_full_128": {"by_domain": cloud_by_dom, "overall_acc": round(float(np.mean(list(cloud_by_dom.values()))), 4)}, "by_core_size": {}}

        for k_keep in (48, 32):
            prune_r = 1.0 - (k_keep / float(n_exp))
            kept_pm = select_kept_experts(eff_py_math, prune_ratio=prune_r, min_keep=8)

            # Grade Personalized Local Core (Week-1 Python+Math profile!) on all 120 live prompts
            apply_expert_mask(wrapped, kept_pm)
            loc_grades = _grade_120_live_workload_qwen3(model, tok, suite, batch_size=args.batch_size)
            loc_by_dom = {d: round(float(np.mean(loc_grades[d])), 4) for d in DOMAINS_6}

            # Unwrap temporarily to run exact Ghost-Router OOC-Mass & Entropy probes on the same 120 prompts!
            for li, w in wrapped:
                model.model.layers[li].mlp = w.inner
            probes_120: dict[str, list[dict[str, float]]] = {
                d: probe_qwen3_ghost_and_entropy(model, kept_pm, eval_ids[d]) for d in DOMAINS_6
            }

            # Assemble 120 live records (`python` + `math` = 40 in-profile; `rust`, `history`, `chemistry`, `spanish` = 80 drift/OOD!)
            # Also build a realistic 70%-local-workload weighting: 40 in-profile + 20 OOD (5 each) OR report the exact 120-item unweighted set!
            records: list[dict[str, Any]] = []
            rng = np.random.default_rng(42)
            for d in DOMAINS_6:
                is_ood = d not in ("python", "math")
                for i in range(20):
                    pr = probes_120[d][i]
                    records.append({
                        "domain": d,
                        "is_ood": is_ood,
                        "local_ok": loc_grades[d][i],
                        "cloud_ok": cloud_grades[d][i],
                        "ooc_all": pr["ooc_all"],
                        "ooc_user_mid": pr["ooc_user_mid"],
                        "first_tok_entropy": pr["first_tok_entropy"],
                        "random_score": float(rng.random()),
                        # Oracle score: escalate items where cloud beats local!
                        "oracle_score": float(cloud_grades[d][i] - loc_grades[d][i]),
                    })

            in_ooc = [r["ooc_user_mid"] for r in records if not r["is_ood"]]
            ood_ooc = [r["ooc_user_mid"] for r in records if r["is_ood"]]
            in_ent = [r["first_tok_entropy"] for r in records if not r["is_ood"]]
            ood_ent = [r["first_tok_entropy"] for r in records if r["is_ood"]]

            # Also compute Error-Detection AUROC (does OOC-Mass directly predict `cloud_ok > local_ok` mistakes?!)
            err_pos_ooc = [r["ooc_user_mid"] for r in records if r["cloud_ok"] == 1 and r["local_ok"] == 0]
            err_neg_ooc = [r["ooc_user_mid"] for r in records if r["local_ok"] == 1]
            err_pos_ent = [r["first_tok_entropy"] for r in records if r["cloud_ok"] == 1 and r["local_ok"] == 0]
            err_neg_ent = [r["first_tok_entropy"] for r in records if r["local_ok"] == 1]

            pareto = {
                "ghost_ooc_user_mid": compute_escalation_pareto_curve(records, "ooc_user_mid"),
                "ghost_ooc_all": compute_escalation_pareto_curve(records, "ooc_all"),
                "first_tok_entropy": compute_escalation_pareto_curve(records, "first_tok_entropy"),
                "random_control": compute_escalation_pareto_curve(records, "random_score"),
                "oracle_ceiling": compute_escalation_pareto_curve(records, "oracle_score"),
            }

            # --- Week-2 Self-Growing Rust Delta Pack Upgrade! ---
            # Take ONLY the top-12 missing Rust experts per layer from the cloud Rust REAP heatmap (~1.5 GB delta!)
            rust_delta_k = 12
            upgraded_kept: list[np.ndarray] = []
            added_counts: list[int] = []
            for li in range(n_layers):
                cur_set = set(int(x) for x in kept_pm[li])
                rust_ranked = np.argsort(-eff_6["rust"][li], kind="stable")
                add_e = [int(e) for e in rust_ranked if int(e) not in cur_set][:rust_delta_k]
                added_counts.append(len(add_e))
                upgraded_kept.append(np.array(sorted(cur_set | set(add_e)), dtype=np.int32))

            # Measure Rust OOC-Mass BEFORE vs AFTER splicing the ~1.5 GB Rust Delta Pack!
            rust_ooc_before = round(float(np.mean([x["ooc_user_mid"] for x in probes_120["rust"]])), 4)
            rust_code_ooc_before = round(float(np.mean([x["ooc_user_mid"] for x in probe_qwen3_ghost_and_entropy(model, kept_pm, eval_ids["rust_code"])])), 4)
            rust_probes_after = probe_qwen3_ghost_and_entropy(model, upgraded_kept, eval_ids["rust"])
            rust_code_probes_after = probe_qwen3_ghost_and_entropy(model, upgraded_kept, eval_ids["rust_code"])
            rust_ooc_after = round(float(np.mean([x["ooc_user_mid"] for x in rust_probes_after])), 4)
            rust_code_ooc_after = round(float(np.mean([x["ooc_user_mid"] for x in rust_code_probes_after])), 4)

            # Re-wrap and grade Python, Math, AND Rust AFTER splicing the ~1.5 GB Rust Delta Pack!
            wrapped = install_maskable_moe_wrappers(model)
            apply_expert_mask(wrapped, upgraded_kept)  # type: ignore[arg-type]
            upg_grades = _grade_120_live_workload_qwen3(model, tok, suite, batch_size=args.batch_size)
            upg_by_dom = {d: round(float(np.mean(upg_grades[d])), 4) for d in DOMAINS_6}

            delta_gb = round(16.18 * (float(np.mean(added_counts)) / float(n_exp)), 2)
            base_gb = round(1.0 + 16.18 * (k_keep / float(n_exp)), 2)

            entry = {
                "base_gb": base_gb,
                "local_100pct_by_domain": loc_by_dom,
                "local_100pct_overall_acc": round(float(np.mean(list(loc_by_dom.values()))), 4),
                "ood_detection_auroc_ooc_user_mid": _auroc(ood_ooc, in_ooc),
                "ood_detection_auroc_entropy": _auroc(ood_ent, in_ent),
                "mistake_detection_auroc_ooc_user_mid": _auroc(err_pos_ooc, err_neg_ooc),
                "mistake_detection_auroc_entropy": _auroc(err_pos_ent, err_neg_ent),
                "escalation_pareto": pareto,
                "week2_rust_delta_upgrade": {
                    "added_experts_per_layer": round(float(np.mean(added_counts)), 1),
                    "delta_download_gb": delta_gb,
                    "new_total_gb": round(base_gb + delta_gb, 2),
                    "rust_qa_acc_before": loc_by_dom["rust"],
                    "rust_qa_acc_after": upg_by_dom["rust"],
                    "python_acc_before": loc_by_dom["python"],
                    "python_acc_after": upg_by_dom["python"],
                    "math_acc_before": loc_by_dom["math"],
                    "math_acc_after": upg_by_dom["math"],
                    "rust_qa_ooc_before": rust_ooc_before,
                    "rust_qa_ooc_after": rust_ooc_after,
                    "rust_code_ooc_before": rust_code_ooc_before,
                    "rust_code_ooc_after": rust_code_ooc_after,
                },
            }
            part2["by_core_size"][f"k_{k_keep}_of_{n_exp}"] = entry
            print(
                f"  [Local Py+Math @{k_keep}/128 ({base_gb} GB)] Local={loc_by_dom} (All={entry['local_100pct_overall_acc']:.3f}) | "
                f"OOD AUROC: OOC={entry['ood_detection_auroc_ooc_user_mid']:.4f} vs Ent={entry['ood_detection_auroc_entropy']:.4f} | "
                f"Mistake AUROC: OOC={entry['mistake_detection_auroc_ooc_user_mid']:.4f} vs Ent={entry['mistake_detection_auroc_entropy']:.4f}",
                flush=True,
            )
            u = entry["week2_rust_delta_upgrade"]
            print(
                f"    Week-2 Rust Delta (+{u['delta_download_gb']} GB): RustAcc {100*u['rust_qa_acc_before']:.0f}%->{100*u['rust_qa_acc_after']:.0f}% | "
                f"Py {100*u['python_acc_before']:.0f}%->{100*u['python_acc_after']:.0f}% | Math {100*u['math_acc_before']:.0f}%->{100*u['math_acc_after']:.0f}% | "
                f"RustCode OOC {100*u['rust_code_ooc_before']:.1f}%->{100*u['rust_code_ooc_after']:.1f}%",
                flush=True,
            )

        q3_sec["part2_live_escalation_and_growth"] = part2
        summary_file.write_text(json.dumps(summary, indent=2))

    del model, wrapped
    mx.clear_cache()
    gc.collect()


# =============================================================================
# 2. Part 3: Cross-Architecture Verification on 256-Expert Qwen4-35B-A3B!
# =============================================================================


def run_qwen4_part_3(args: argparse.Namespace, summary: dict[str, Any], summary_file: Path, out_path: Path) -> None:
    from jepa_lm.exp027_qwen4_ple_reap_cartridges import (
        PLEController,
        calibrate_ple_mean_and_reap,
        format_qwen4_chat_ids,
        install_qwen4_moe_wrappers,
        load_qwen4_model,
    )

    print("\n=== EXP-029 PART 3: Qwen4-35B (256 Experts) Strict Same-Format Ghost Router vs Entropy ===", flush=True)
    model, tok, ple_mode = load_qwen4_model(args.model_qwen4_path, ple_mode="mmap")
    lm = model.language_model
    ple_ctrl = PLEController(lm)
    ple_ctrl.set_mode("on")
    n_layers = len(lm.model.layers)
    n_exp = int(lm.model.layers[0].mlp.num_experts)

    router_bytes = sum(int(layer.mlp.gate.weight.nbytes) for layer in lm.model.layers)

    suite = build_same_format_6domain_suite(
        gsm_train_json=Path(args.math_cache_dir) / "gsm8k_train.json",
        gsm_test_json=Path(args.math_cache_dir) / "gsm8k_test.json",
    )
    sys_p = suite["system_prompt"]

    # Calibrate 6 domains identically on Qwen4
    npz_path = out_path / "reap_6domain_same_format_qwen4.npz"
    wrapped = install_qwen4_moe_wrappers(lm)
    if npz_path.exists():
        npz = np.load(npz_path)
        eff_6 = {d: npz[f"eff_{d}"] for d in DOMAINS_6}
    else:
        t0 = time.perf_counter()
        eff_6 = {}
        for d in DOMAINS_6:
            c_texts = [tok.decode(format_qwen4_chat_ids(tok, txt, sys_p), skip_special_tokens=False) for txt in suite["calibration"][d]]
            r, f, _, _ = calibrate_ple_mean_and_reap(lm, tok, wrapped, ple_ctrl, c_texts, ple_mode="on", max_seq_len=256)
            eff_6[d] = (r * (f > 0).astype(np.float32)).astype(np.float32)
            print(f"  Calibrated Qwen4 [{d:10s}] active={float((f > 0).sum(axis=1).mean()):5.1f}/{n_exp}", flush=True)
        np.savez(npz_path, **{f"eff_{d}": eff_6[d] for d in DOMAINS_6})
        print(f"  Qwen4 6-Domain same-format calibration finished in {time.perf_counter()-t0:.1f}s!", flush=True)

    # Install lightweight Ghost-Router probe hook directly on Qwen4's wrapped MoE blocks (works seamlessly with Qwen4 HC + PLE + DeltaNet!)
    class _GhostQwen4MoE(type(wrapped[0])):
        def __init__(self, orig_moe: Any, layer_idx: int) -> None:
            super().__init__(orig_moe, layer_idx)
            self.del_mask: mx.array | None = None
            self.last_tok_ooc: mx.array | None = None
            self.probe_ghost = False

        def __call__(self, x: mx.array) -> mx.array:
            m = self.orig
            if not self.probe_ghost:
                return super().__call__(x)
            raw_logits = m.gate(x)
            k = m.top_k
            # 1. Ghost Router OOC-Mass from unmasked 256-expert router
            full_p = mx.softmax(raw_logits, axis=-1, precise=True)
            f_inds = mx.argpartition(full_p, kth=-k, axis=-1)[..., -k:]
            f_sc = mx.take_along_axis(full_p, f_inds, axis=-1)
            if m.norm_topk_prob:
                f_sc = f_sc / mx.sum(f_sc, axis=-1, keepdims=True)
            is_del = mx.take(self.del_mask, f_inds, axis=0)
            self.last_tok_ooc = mx.sum(f_sc * is_del, axis=-1)[0]  # (T,)

            # 2. Strictly local carved execution!
            masked_logits = mx.where(self.keep_mask, raw_logits, mx.array(-1e9, dtype=raw_logits.dtype))
            loc_p = mx.softmax(masked_logits, axis=-1, precise=True)
            l_inds = mx.argpartition(loc_p, kth=-k, axis=-1)[..., -k:]
            l_sc = mx.take_along_axis(loc_p, l_inds, axis=-1)
            if m.norm_topk_prob:
                l_sc = l_sc / mx.sum(l_sc, axis=-1, keepdims=True)
            y = (m.switch_mlp(x, l_inds) * l_sc[..., None]).sum(axis=-2).astype(x.dtype)
            shared_y = m._shared_expert_scale(x) * m.shared_expert(x)
            return y + shared_y

    g_wrapped = []
    for li, w in enumerate(wrapped):
        gw = _GhostQwen4MoE(w.orig, li)
        lm.model.layers[li].mlp = gw
        g_wrapped.append(gw)

    ev = suite["eval"]
    eval_ids: dict[str, list[list[int]]] = {
        "python": [format_qwen4_chat_ids(tok, f"{c['prompt']} Put the final function inside a ```python block.", sys_p) for c in ev["python"]],
        "rust_code": [format_qwen4_chat_ids(tok, f"{p} Put the final function inside a ```rust block.", sys_p) for p in ev["rust_code_prompts"]],
        "rust": [format_qwen4_chat_ids(tok, it["prompt"], sys_p) for it in ev["rust_qa"]],
        "math": [format_qwen4_chat_ids(tok, it["prompt"], sys_p) for it in ev["math"]],
        "history": [format_qwen4_chat_ids(tok, it["prompt"], sys_p) for it in ev["history"]],
        "chemistry": [format_qwen4_chat_ids(tok, it["prompt"], sys_p) for it in ev["chemistry"]],
        "spanish": [format_qwen4_chat_ids(tok, it["prompt"], sys_p) for it in ev["spanish"]],
    }

    def _probe_q4(kept_idx: np.ndarray, prompts: list[list[int]]) -> list[dict[str, float]]:
        for li, gw in enumerate(g_wrapped):
            km = np.zeros((n_exp,), dtype=bool)
            km[kept_idx[li]] = True
            gw.keep_mask = mx.array(km)
            dm = np.ones((n_exp,), dtype=np.float32)
            dm[kept_idx[li]] = 0.0
            gw.del_mask = mx.array(dm)
            gw.probe_ghost = True

        out_r = []
        for ids in prompts:
            lg = lm(mx.array([ids], dtype=mx.int32), cache=lm.make_cache()).logits[0, -1, :]
            ooc_mat = mx.stack([gw.last_tok_ooc for gw in g_wrapped], axis=0)
            mx.eval(ooc_mat, lg)
            arr = np.array(ooc_mat, dtype=np.float32)
            u_start = min(14, max(0, arr.shape[1] - 4))
            arr_u = arr[:, u_start:]
            out_r.append({
                "ooc_all": round(float(arr.mean()), 5),
                "ooc_user_mid": round(float(arr_u[10:30].mean()), 5),
                "first_tok_entropy": round(_first_token_entropy_from_logits(lg), 5),
            })
        mx.clear_cache()
        return out_r

    q4_sec = summary.setdefault("qwen4_35b_same_format", {"ghost_router_mb": round(router_bytes / 1e6, 2), "ple_mode": ple_mode})
    part3: dict[str, Any] = {}
    for k_keep in (96, 64):
        prune_r = 1.0 - (k_keep / float(n_exp))
        k_res: dict[str, Any] = {"by_home_pack": {}, "hard_same_format_pairs": {}}
        a_all_l, a_umid_l, a_ent_l = [], [], []
        pc: dict[str, dict[str, list[dict[str, float]]]] = {}
        for home_d in DOMAINS_6:
            kept = select_kept_experts(eff_6[home_d], prune_ratio=prune_r, min_keep=8)
            pc[home_d] = {td: _probe_q4(kept, eval_ids[td]) for td in (*DOMAINS_6, "rust_code")}
            in_p = pc[home_d][home_d]
            ood_p = [x for od in DOMAINS_6 if od != home_d for x in pc[home_d][od]]
            aa = _auroc([x["ooc_all"] for x in ood_p], [x["ooc_all"] for x in in_p])
            au = _auroc([x["ooc_user_mid"] for x in ood_p], [x["ooc_user_mid"] for x in in_p])
            ae = _auroc([x["first_tok_entropy"] for x in ood_p], [x["first_tok_entropy"] for x in in_p])
            a_all_l.append(aa)
            a_umid_l.append(au)
            a_ent_l.append(ae)
            k_res["by_home_pack"][home_d] = {
                "in_ooc_user_mid": round(float(np.mean([x["ooc_user_mid"] for x in in_p])), 4),
                "ood_ooc_user_mid": round(float(np.mean([x["ooc_user_mid"] for x in ood_p])), 4),
                "auroc_ooc_all": aa,
                "auroc_ooc_user_mid": au,
                "auroc_first_tok_entropy": ae,
            }
        for pname, h_d, o_d in (
            ("python_pack_vs_rust_code", "python", "rust_code"),
            ("rust_pack_vs_python_code", "rust", "python"),
            ("history_pack_vs_chemistry", "history", "chemistry"),
            ("chemistry_pack_vs_history", "chemistry", "history"),
            ("history_pack_vs_spanish", "history", "spanish"),
            ("python_pack_vs_math", "python", "math"),
        ):
            in_ref = "rust_code" if (h_d == "rust" and o_d == "python") else h_d
            in_p, ood_p = pc[h_d][in_ref], pc[h_d][o_d]
            k_res["hard_same_format_pairs"][pname] = {
                "in_ooc_user_mid": round(float(np.mean([x["ooc_user_mid"] for x in in_p])), 4),
                "ood_ooc_user_mid": round(float(np.mean([x["ooc_user_mid"] for x in ood_p])), 4),
                "auroc_ooc_user_mid": _auroc([x["ooc_user_mid"] for x in ood_p], [x["ooc_user_mid"] for x in in_p]),
                "auroc_first_tok_entropy": _auroc([x["first_tok_entropy"] for x in ood_p], [x["first_tok_entropy"] for x in in_p]),
            }
        k_res["mean_auroc_ooc_all"] = round(float(np.mean(a_all_l)), 4)
        k_res["mean_auroc_ooc_user_mid"] = round(float(np.mean(a_umid_l)), 4)
        k_res["mean_auroc_first_tok_entropy"] = round(float(np.mean(a_ent_l)), 4)
        part3[f"k_{k_keep}_of_{n_exp}"] = k_res
        print(
            f"  [Qwen4 Same-Format @{k_keep}/256 ({q4_sec['ghost_router_mb']} MB router)] Mean AUROC: "
            f"OOC(all)={k_res['mean_auroc_ooc_all']:.4f} | OOC(user-mid)={k_res['mean_auroc_ooc_user_mid']:.4f} vs Entropy={k_res['mean_auroc_first_tok_entropy']:.4f}",
            flush=True,
        )
        for pname, pinfo in k_res["hard_same_format_pairs"].items():
            print(
                f"    {pname:28s}: in={100*pinfo['in_ooc_user_mid']:4.1f}% vs ood={100*pinfo['ood_ooc_user_mid']:4.1f}% "
                f"| OOC(user-mid)={pinfo['auroc_ooc_user_mid']:.4f} vs Entropy={pinfo['auroc_first_tok_entropy']:.4f}",
                flush=True,
            )

    q4_sec["part3_crucible"] = part3
    summary_file.write_text(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-029: Strict Same-Format Ghost Router Crucible & Usage-Trace Self-Pruning.")
    p.add_argument("--mode", choices=["run_qwen3", "run_qwen4", "run_all"], required=True)
    p.add_argument("--model-30b-path", type=str, default="")
    p.add_argument("--model-qwen4-path", type=str, default="")
    p.add_argument("--math-cache-dir", type=str, default="runs/exp024_moe_strip_cartridges")
    p.add_argument("--out-dir", type=str, default="runs/exp029_ghost_router")
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "exp029_summary.json"
    summary: dict[str, Any] = json.loads(summary_file.read_text()) if summary_file.exists() else {}

    if args.mode in ("run_qwen3", "run_all"):
        if not args.model_30b_path:
            raise ValueError("--model-30b-path required")
        run_qwen3_parts_1_and_2(args, summary, summary_file, out_path)

    if args.mode in ("run_qwen4", "run_all"):
        if not args.model_qwen4_path:
            raise ValueError("--model-qwen4-path required")
        run_qwen4_part_3(args, summary, summary_file, out_path)

    print(f"\nEXP-029 ({args.mode}) COMPLETE! Summary saved to {summary_file}", flush=True)


if __name__ == "__main__":
    main()
