"""Unit tests for EXP-033 Two-Stage Ghost Router Watchdog and Privacy-Safe Heatmap Aggregator."""

from __future__ import annotations

import numpy as np

from jepa_lm.exp033_elastic_engine_ops import (
    PrivacySafeHeatmapAggregator,
    TwoStageGhostWatchdog,
    calibrate_watchdog_thresholds,
    compute_roc_auc,
)


def test_two_stage_watchdog_catches_sibling_language_shift() -> None:
    # In-domain Python prompts: low prefill OOC (~0.25) AND low decode OOC (~0.24)
    id_pre = [0.22, 0.25, 0.28, 0.24, 0.27, 0.26, 0.23, 0.29]
    id_dec = [0.21, 0.24, 0.26, 0.23, 0.25, 0.22, 0.27, 0.25]
    # Hard sibling-language Rust-code prompts: low prefill OOC (~0.26, shared English!) BUT high decode OOC (~0.52!)
    rust_pre = [0.25, 0.27, 0.24, 0.26, 0.27, 0.25]
    rust_dec = [0.49, 0.54, 0.51, 0.56, 0.48, 0.53]
    # Obvious OOD Chemistry prompt: high prefill OOC (~0.62) -> caught at Stage 1 with 0 decode tokens!
    chem_pre = 0.62

    tau_p, tau_d = calibrate_watchdog_thresholds(id_pre, id_dec, fpr_budget=0.05)
    wd = TwoStageGhostWatchdog(tau_prefill=tau_p, tau_decode=tau_d, watchdog_tokens=16)

    # 1. Chemistry caught immediately at prefill (0 tokens spent!)
    d_chem = wd.decide(chem_pre)
    assert d_chem.escalate and d_chem.stage == "prefill" and d_chem.local_tokens_spent == 0

    # 2. All Rust-code prompts caught at Stage 2 decode watchdog (16 tokens spent!)
    rust_caught = [wd.decide(p, d) for p, d in zip(rust_pre, rust_dec)]
    assert all(x.escalate and x.stage == "decode_watchdog" and x.local_tokens_spent == 16 for x in rust_caught)

    # 3. Prefill-only AUROC on Rust is weak, while decode-watchdog AUROC is 1.0000!
    assert compute_roc_auc(rust_pre, id_pre) < 0.85
    assert compute_roc_auc(rust_dec, id_dec) == 1.0


def test_privacy_safe_heatmap_enforces_token_floor_and_coarse_bundles() -> None:
    agg = PrivacySafeHeatmapAggregator(num_layers=4, num_experts=32, min_privacy_tokens=500, min_bundle_k=8)
    assert agg.nbytes == 4 * 32 * 4  # Order-stripped fixed matrix, zero prompt/sequence buffers!

    kept = [np.arange(16, dtype=np.int32) for _ in range(4)]
    batch = np.zeros((4, 32), dtype=np.float32)
    batch[:, 16:28] = 5.0

    # Below 500-token privacy floor -> MUST return None!
    agg.ingest_batch_summary(batch, n_tokens=200)
    assert agg.propose_coarse_delta_bundle(kept, add_k=4) is None

    # Above 500-token privacy floor -> returns coarse bundle of >= min_bundle_k (8) missing experts, disjoint from kept!
    agg.ingest_batch_summary(batch, n_tokens=350)
    bundle = agg.propose_coarse_delta_bundle(kept, add_k=4)
    assert bundle is not None and len(bundle) == 4
    for li in range(4):
        assert len(bundle[li]) == 8
        assert set(bundle[li].tolist()).isdisjoint(set(kept[li].tolist()))
