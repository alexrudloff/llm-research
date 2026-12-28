"""EXP-031B: Surgical Ablation — Does 4-Bit Re-Quantization Fuse Destroy Small Expert-SFT Deltas?
And How Much Does Unfreezing `lo` Router Rows vs Storing Upgraded Delta Experts at 8-Bit / Unfused LoRA Recover?

Runs cleanly after EXP-031 on the exact same Riemann-8K (240 train / 60 held-out test) & Code-40 benchmarks:
  1. `modeA_pre_fuse_bf16`  : Mode A (Frozen Spine/Attn/Gate/Top-16, ONLY 32 delta experts r=12) evaluated BEFORE 4-bit fuse!
  2. `modeA_fused_8bit`     : Exact same trained Mode A delta experts fused cleanly into 8-bit (`g=64`) QuantizedSwitchLinear!
  3. `modeA_fused_4bit`     : Exact same trained Mode A delta experts fused into 4-bit (`g=64`) QuantizedSwitchLinear!
  4. `modeB_append8_8bit`   : Mode B (ALL 48 existing Code+Spine experts 100% FROZEN + `+8` anchored Lean experts)
                              evaluated BOTH pre-fuse AND fused to 8-bit (`+1.85 GB`, zero quantization rounding loss!) vs 4-bit!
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
import numpy as np
from mlx_lm import load as mlx_load
from mlx_lm.models.switch_layers import SwitchLinear
from mlx_lm.tuner.lora import LoRASwitchLinear

from jepa_lm.exp024_benchmarks import build_extended_world_knowledge_suite, load_math_benchmarks_from_json
from jepa_lm.exp024_moe_strip_and_cartridges import format_chat_ids, model_weight_nbytes
from jepa_lm.exp028_modular_moe_skill_atlas import CODE_SYS
from jepa_lm.exp028_skill_atlas_bench import (
    build_extended_python_coding_bench_40,
    build_heldout_prose_eval_40,
)
from jepa_lm.exp030_lowbit_mixed_precision_packs import install_mlps
from jepa_lm.exp031_expert_sft_ops import (
    LEAN_SYS,
    partition_spine_and_delta_experts,
    select_append_init_experts,
    split_riemann8k_disjoint,
)
from jepa_lm.exp031_frozen_spine_expert_sft import (
    ModularUpgradeMoEBlock,
    TrainableSwitchGLU,
    build_supervised_tokens,
    eval_preservation_suite,
    evaluate_riemann8k_heldout,
    install_frozen_spine_modeA,
    install_frozen_spine_modeB_append,
    measure_append_routing_rates,
    train_modular_sft,
)


def _fuse_lora_switch_to_bits(proj: LoRASwitchLinear, bits: int, group_size: int = 64) -> nn.Module:
    """Fuse a LoRASwitchLinear directly into `bits`-bit QuantizedSwitchLinear (`bits=8` preserves small SFT deltas!)."""
    fused_fp: SwitchLinear = proj.fuse(dequantize=True)
    return fused_fp.to_quantized(group_size=group_size, bits=bits, mode="affine")


def fuse_blocks_to_bits(blocks: list[ModularUpgradeMoEBlock], bits: int, group_size: int = 64) -> None:
    """Fuse trainable `lo_mlp` LoRASwitchLinear modules to `bits`-bit QuantizedSwitchLinear (8-bit or 4-bit)."""
    for blk in blocks:
        if blk.lo_mlp is not None and isinstance(blk.lo_mlp, TrainableSwitchGLU):
            lo = blk.lo_mlp
            gp = _fuse_lora_switch_to_bits(lo.gate_proj, bits, group_size) if isinstance(lo.gate_proj, LoRASwitchLinear) else lo.gate_proj
            up = _fuse_lora_switch_to_bits(lo.up_proj, bits, group_size) if isinstance(lo.up_proj, LoRASwitchLinear) else lo.up_proj
            dp = _fuse_lora_switch_to_bits(lo.down_proj, bits, group_size) if isinstance(lo.down_proj, LoRASwitchLinear) else lo.down_proj
            blk.lo_mlp = TrainableSwitchGLU(gp, up, dp, lo.activation)
        mx.eval(blk.parameters())
    mx.clear_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-031B: Pre-Fuse vs 8-Bit Fuse vs 4-Bit Fuse Surgical Ablation")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--reap-npz", type=str, default="runs/exp028_modular_moe/reap_5domain_qwen3_30b.npz")
    parser.add_argument("--math-cache-dir", type=str, default="runs/exp024_moe_strip_cartridges")
    parser.add_argument("--datasets-dir", type=str, default="runs/exp031_frozen_spine_experts/datasets")
    parser.add_argument("--out-dir", type=str, default="runs/exp031_frozen_spine_experts")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    out_path = Path(args.out_dir) / "exp031b_fuse_ablation.json"
    t0 = time.perf_counter()
    print(f"[EXP-031B] Loading Qwen3-30B-A3B from {args.model_path} ...", flush=True)
    model, tokenizer = mlx_load(args.model_path)
    orig_mlps = [layer.mlp for layer in model.model.layers]

    reap_npz = np.load(args.reap_npz)
    eff_unified, eff_code, eff_math = reap_npz["eff_unified"], reap_npz["eff_code"], reap_npz["eff_math"]
    spine16_code, delta32_code = partition_spine_and_delta_experts(eff_unified, eff_code, k_total=48, k_spine=16)
    kept48_code = [np.concatenate([s, d]) for s, d in zip(spine16_code, delta32_code)]
    append8_init = select_append_init_experts(eff_math, k_append=8)

    _, gsm_test, _ = load_math_benchmarks_from_json(args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=40, math_limit=1)
    code_bench_40 = build_extended_python_coding_bench_40()
    _, facts_core_60, facts_lt_60, _ = build_extended_world_knowledge_suite()
    prose_eval_40 = build_heldout_prose_eval_40()

    r8k_all = json.loads((Path(args.datasets_dir) / "riemann8k_320.json").read_text())
    r8k_train, r8k_test = split_riemann8k_disjoint(r8k_all, n_train=240, n_test=60, seed=31)
    r8k_train_pairs = [
        p for r in r8k_train if (p := build_supervised_tokens(tokenizer, r["user"], r["proof"], LEAN_SYS, max_seq_len=960)) is not None
    ]
    anchor_prompts = (
        [format_chat_ids(tokenizer, c["prompt"], CODE_SYS) for c in code_bench_40[:8]]
        + [tokenizer.encode(p) for p in prose_eval_40[:4]]
        + [tokenizer.encode(f["prompt"]) for f in facts_core_60[:4]]
    )
    lean_route_prompts = [format_chat_ids(tokenizer, r["user"], LEAN_SYS) for r in r8k_test[:16]]
    offdom_route_prompts = {
        "code": [format_chat_ids(tokenizer, c["prompt"], CODE_SYS) for c in code_bench_40[8:24]],
        "facts": [tokenizer.encode(f["prompt"]) for f in facts_core_60[8:24]],
        "prose": [tokenizer.encode(p) for p in prose_eval_40[8:24]],
    }

    summary: dict[str, Any] = {}

    # 1. Mode A: Train ONCE -> Evaluate Pre-Fuse (unfused LoRA) vs Fused 8-Bit vs Fused 4-Bit!
    print("\n=== [EXP-031B.1] Mode A: Pre-Fuse vs 8-Bit Fuse vs 4-Bit Fuse ===", flush=True)
    blks = install_frozen_spine_modeA(model, orig_mlps, spine16_code, delta32_code, lora_rank=12, lora_scale=1.0)
    tr_a = train_modular_sft(model, blks, r8k_train_pairs, steps=args.steps, grad_accum=4, lr=1.5e-4, seed=31)
    # 1a: Pre-fuse (bf16 LoRA active)
    pre_a = {"actual_gb": round(model_weight_nbytes(model) / 1e9, 3), "train": tr_a}
    pre_a.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
    pre_a.update(eval_preservation_suite(model, tokenizer, gsm_test, None, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_facts_prose=False, batch_size=args.batch_size))
    summary["modeA_pre_fuse"] = pre_a
    print(f"  [Mode A PRE-FUSE] {pre_a}", flush=True)

    # Save LoRA copies so we can fuse BOTH 8-bit and 4-bit from the EXACT SAME trained weights!
    saved_lo = [blk.lo_mlp for blk in blks]
    fuse_blocks_to_bits(blks, bits=8, group_size=64)
    f8_a = {"actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
    f8_a.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
    summary["modeA_fused_8bit"] = f8_a
    print(f"  [Mode A FUSED-8BIT] {f8_a}", flush=True)

    for blk, lo_orig in zip(blks, saved_lo):
        blk.lo_mlp = lo_orig
    fuse_blocks_to_bits(blks, bits=4, group_size=64)
    f4_a = {"actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
    f4_a.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
    summary["modeA_fused_4bit"] = f4_a
    print(f"  [Mode A FUSED-4BIT] {f4_a}", flush=True)

    install_mlps(model, orig_mlps); del blks, saved_lo; mx.clear_cache(); gc.collect()
    out_path.write_text(json.dumps(summary, indent=2))

    # 2. Mode B (Anchored +8 Expansion Experts): Pre-Fuse vs 8-Bit Fuse (+1.85 GB) vs 4-Bit Fuse (+1.02 GB)!
    print("\n=== [EXP-031B.2] Mode B (Anchored +8): Pre-Fuse vs 8-Bit Fuse vs 4-Bit Fuse ===", flush=True)
    blks_b = install_frozen_spine_modeB_append(model, orig_mlps, kept48_code, append8_init, lora_rank=16, lora_scale=1.0, init_bias=-0.15)
    tr_b = train_modular_sft(
        model, blks_b, r8k_train_pairs, steps=args.steps, grad_accum=4, lr=2.0e-4,
        anchor_prompts=anchor_prompts, anchor_weight=0.5, anchor_margin=0.6, seed=31,
    )
    r_b = measure_append_routing_rates(model, blks_b, lean_route_prompts, offdom_route_prompts)
    pre_b = {"actual_gb": round(model_weight_nbytes(model) / 1e9, 3), "train": tr_b, "routing": r_b}
    pre_b.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
    pre_b.update(eval_preservation_suite(model, tokenizer, gsm_test, None, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_facts_prose=False, batch_size=args.batch_size))
    summary["modeB_anchored_pre_fuse"] = pre_b
    print(f"  [Mode B PRE-FUSE] {pre_b}", flush=True)

    saved_lo_b = [blk.lo_mlp for blk in blks_b]
    fuse_blocks_to_bits(blks_b, bits=8, group_size=64)
    f8_b = {"actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
    f8_b.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
    f8_b.update(eval_preservation_suite(model, tokenizer, gsm_test, None, code_bench_40, facts_core_60, facts_lt_60, prose_eval_40, include_facts_prose=False, batch_size=args.batch_size))
    summary["modeB_anchored_fused_8bit"] = f8_b
    print(f"  [Mode B FUSED-8BIT] {f8_b}", flush=True)

    for blk, lo_orig in zip(blks_b, saved_lo_b):
        blk.lo_mlp = lo_orig
    fuse_blocks_to_bits(blks_b, bits=4, group_size=64)
    f4_b = {"actual_gb": round(model_weight_nbytes(model) / 1e9, 3)}
    f4_b.update(evaluate_riemann8k_heldout(model, tokenizer, r8k_test, gen_limit=24, batch_size=8))
    summary["modeB_anchored_fused_4bit"] = f4_b
    print(f"  [Mode B FUSED-4BIT] {f4_b}", flush=True)

    install_mlps(model, orig_mlps); del blks_b, saved_lo_b; mx.clear_cache(); gc.collect()
    summary["wall_sec"] = round(time.perf_counter() - t0, 1)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[EXP-031B COMPLETE] Saved {out_path} in {summary['wall_sec']}s", flush=True)


if __name__ == "__main__":
    main()
