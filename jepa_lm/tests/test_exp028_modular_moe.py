"""Unit tests for EXP-028 5-domain benchmarks, 40 executable Python solutions, and Venn/modular pack math."""

import numpy as np

from jepa_lm.exp025_frontier_bench import verify_python_solution
from jepa_lm.exp028_skill_atlas_bench import (
    DOMAINS_5,
    analyze_5way_skill_atlas,
    build_5domain_calibration_sets,
    build_extended_python_coding_bench_40,
    build_heldout_prose_eval_40,
    build_modular_pack_plan,
    compute_union_expert_sets,
)


def test_5domain_calibration_sets_balanced_and_disjoint():
    cals = build_5domain_calibration_sets(gsm_train_json=None)
    assert tuple(cals.keys()) == DOMAINS_5
    for d in DOMAINS_5:
        assert len(cals[d]) == 40, f"{d} expected 40 texts, got {len(cals[d])}"
    # Prose cal and prose eval must be 100% disjoint!
    eval_prose = build_heldout_prose_eval_40()
    assert len(eval_prose) == 40
    assert set(cals["prose"]).isdisjoint(set(eval_prose))


def test_all_40_python_coding_reference_solutions_execute_and_pass():
    bench = build_extended_python_coding_bench_40()
    assert len(bench) == 40
    assert len({b["id"] for b in bench}) == 40
    for item in bench:
        wrapped = f"```python\n{item['reference']}```"
        assert verify_python_solution(wrapped, item["tests"]), f"Failed reference: {item['id']}"


def test_5way_venn_diagram_and_modular_pack_plan_exact():
    # Construct synthetic 4-layer x 16-expert scores where experts 0..1 are universal, 2..3 per-domain unique!
    scores = {}
    for idx, d in enumerate(DOMAINS_5):
        s = np.zeros((4, 16), dtype=np.float32)
        s[:, 0:2] = 10.0  # shared by all 5 domains
        s[:, 2 + 2 * idx : 4 + 2 * idx] = 5.0  # 2 unique experts per domain
        scores[d] = s

    # keep_ratio=0.25 -> 4 experts per domain (2 universal + 2 unique), Wait: min_keep=8 overrides 4 -> use 32 experts!
    scores32 = {}
    for idx, d in enumerate(DOMAINS_5):
        s = np.zeros((6, 32), dtype=np.float32)
        s[:, 0:4] = 10.0  # 4 universal experts
        s[:, 4 + 4 * idx : 8 + 4 * idx] = 5.0  # 4 unique experts per domain (4 + 20 = 24 <= 32)
        scores32[d] = s

    atlas = analyze_5way_skill_atlas(scores32, keep_ratios=(0.25,))
    r25 = atlas["by_ratio"]["keep_25.0pct"]
    assert r25["keep_experts_per_layer"] == 8
    assert r25["mean_universal_all5_experts"] == 4.0
    assert r25["mean_union_all5_experts"] == 24.0
    assert r25["pairwise_overlap_matrix"]["math"]["code"] == 0.5
    for d in DOMAINS_5:
        assert r25["mean_unique_to_single_domain"][d] == 4.0

    # Verify modular pack plan reconstructs every domain's exact active expert set!
    kept = {d: np.tile(np.array([0, 1, 2, 3, 4 + 4 * i, 5 + 4 * i, 6 + 4 * i, 7 + 4 * i]), (6, 1)) for i, d in enumerate(DOMAINS_5)}
    plan = build_modular_pack_plan(kept, pin_min_domains=3)
    assert plan["mean_spine_experts"] == 4.0
    for d in DOMAINS_5:
        assert plan["mean_delta_experts"][d] == 4.0
        for l in range(6):
            rebuilt = set(plan["spine_per_layer"][l].tolist()) | set(plan["deltas_per_domain"][d][l].tolist())
            assert rebuilt == set(kept[d][l].tolist())

    unions, mean_u = compute_union_expert_sets(kept["math"], kept["code"])
    assert mean_u == 12.0
    assert len(unions[0]) == 12
