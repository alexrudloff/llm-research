"""Unit tests for EXP-029 strict same-format 6-domain suite and cloud-escalation Pareto simulator."""

from jepa_lm.exp029_same_format_bench import (
    DOMAINS_6,
    build_same_format_6domain_suite,
    compute_escalation_pareto_curve,
    match_short_qa_answer,
)


def test_same_format_6domain_suite_sizes_and_disjointness():
    suite = build_same_format_6domain_suite()
    for d in DOMAINS_6:
        assert len(suite["calibration"][d]) == 30, f"{d} cal expected 30"
    assert len(suite["eval"]["python"]) == 20
    assert len(suite["eval"]["rust_qa"]) == 20
    assert len(suite["eval"]["rust_code_prompts"]) == 20
    assert len(suite["eval"]["math"]) == 20
    assert len(suite["eval"]["history"]) == 20
    assert len(suite["eval"]["chemistry"]) == 20
    assert len(suite["eval"]["spanish"]) == 20
    # Strict prompt disjointness between history cal and history eval
    assert set(suite["calibration"]["history"]).isdisjoint({x["prompt"] for x in suite["eval"]["history"]})


def test_short_qa_matcher_handles_accents_and_numbers():
    assert match_short_qa_answer("La capital es Ciudad de México.", "Ciudad de Mexico")
    assert match_short_qa_answer("El oxígeno (O2).", "oxigeno")
    assert match_short_qa_answer("The oxidation state is -2.", "-2")
    assert not match_short_qa_answer("The oxidation state is +4.", "-2")


def test_escalation_pareto_curve_orders_safest_local():
    # 6 in-domain (local_ok=1, low OOC=0.1) and 4 OOD (local_ok=0, cloud_ok=1, high OOC=0.8)
    recs = [{"local_ok": 1, "cloud_ok": 1, "is_ood": False, "ooc": 0.1} for _ in range(6)]
    recs += [{"local_ok": 0, "cloud_ok": 1, "is_ood": True, "ooc": 0.8} for _ in range(4)]
    curve = compute_escalation_pareto_curve(recs, "ooc", local_fractions=(1.0, 0.6, 0.0))
    assert curve[0]["combined_acc"] == 0.6  # 100% local misses 4 OOD
    assert curve[1]["combined_acc"] == 1.0  # 60% local escalates all 4 OOD -> 100% acc!
    assert curve[1]["ood_recall_escalated"] == 1.0
    assert curve[2]["combined_acc"] == 1.0
