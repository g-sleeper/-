"""Tests for the VRC pre-registration statistics core (Task D)."""

import json
import math

import numpy as np
import pytest

from algorithms.evaluation.preregistration_vrc import (
    ANCHOR_TIEBREAK_ORDER,
    BOOTSTRAP_B,
    BOOTSTRAP_SEED,
    DEV_SEEDS,
    FINAL_SEEDS,
    _guard_dev_seeds,
    audit_m0,
    cluster_bootstrap_mean,
    cluster_bootstrap_mean_diff,
    cluster_bootstrap_pooled_rate,
    evaluate_main_h1,
    evaluate_nocollab_h1,
    evaluate_safety_gate,
    evaluate_secondary_gates,
    load_runs,
    main,
    overall_verdict,
    paired_cluster_bootstrap,
    per_seed_metric,
    pooled_metric,
    row_to_unified,
    select_anchor,
)
from algorithms.evaluation.unified_schema import normalize
from algorithms.ippo import gate_stats


def _run(seed, method, **overrides):
    row = {
        "method": method,
        "seed": seed,
        "all_waiting_total_s": 1000.0,
        "unfinished_waiting_total_s": 100.0,
        "departed_count": 500,
        "trip_records": 500,
        "end_waiting_total_s": 1000.0,
        "end_queue_veh": 1.0,
        "avg_travel_time_s": 300.0,
        "avg_waiting_time_s": 2.0,
        "avg_queue_length_veh": 3.0,
        "fuel_intensity_l_per_100km": 8.5,
        "arrived_count": 50,
        "simulation_duration_s": 300.0,
        "emergency_braking_event_count": 10,
        "passage_count": 4000,
        "ai_frame_interval_seconds": 1.0,
        "availability": {
            "emergency_braking_event_count": "available",
            "passage_count": "available",
        },
    }
    row.update(overrides)
    return normalize(row)


def _runs(seeds, method, m_per_departed=100.0, **overrides):
    out = {}
    for seed in seeds:
        out[seed] = _run(
            seed,
            method,
            all_waiting_total_s=m_per_departed * 100.0,
            departed_count=100,
            **overrides,
        )
    return out


# ---------------------------------------------------------------------------
# 1. Main metric per-seed / pooled
# ---------------------------------------------------------------------------
def test_metric_per_seed_and_pooled():
    runs = {
        1: _run(1, "vrc_full", all_waiting_total_s=200.0, departed_count=50),
        2: _run(2, "vrc_full", all_waiting_total_s=300.0, departed_count=50),
    }
    assert per_seed_metric(runs[1]) == pytest.approx(4.0)
    assert pooled_metric(runs) == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# 2. Anchor selection / tie-break
# ---------------------------------------------------------------------------
def test_select_anchor_lowest_pooled():
    runs = {
        "fixed": _runs(DEV_SEEDS, "fixed", m_per_departed=120.0),
        "senior": _runs(DEV_SEEDS, "senior", m_per_departed=90.0),
        "ippo_v8_ep160": _runs(DEV_SEEDS, "ippo_v8_ep160", m_per_departed=100.0),
        "mappo_cooperative_ep160": _runs(
            DEV_SEEDS, "mappo_cooperative_ep160", m_per_departed=110.0
        ),
    }
    result = select_anchor(runs)
    assert result["selected"] == "senior"


def test_select_anchor_tiebreak_median_then_order():
    # fixed and senior pooled tie exactly; senior median lower -> senior.
    runs = {
        "fixed": _runs(DEV_SEEDS, "fixed", m_per_departed=100.0),
        "senior": _runs(DEV_SEEDS, "senior", m_per_departed=100.0),
    }
    # make senior per-seed median lower: 99.0 vs 100.0
    seeds = sorted(DEV_SEEDS)
    runs["senior"][seeds[0]] = _run(
        seeds[0], "senior", all_waiting_total_s=9500.0, departed_count=100
    )
    result = select_anchor(runs, methods=("fixed", "senior"))
    assert result["selected"] == "senior"
    assert result["tiebreak_applied"] is True


def test_select_anchor_tiebreak_frozen_order():
    # identical pooled AND median -> frozen order senior first.
    runs = {
        "fixed": _runs(DEV_SEEDS, "fixed", m_per_departed=100.0),
        "senior": _runs(DEV_SEEDS, "senior", m_per_departed=100.0),
        "ippo_v8_ep160": _runs(
            DEV_SEEDS, "ippo_v8_ep160", m_per_departed=100.0
        ),
    }
    result = select_anchor(runs, methods=("fixed", "ippo_v8_ep160", "senior"))
    assert result["selected"] == "senior"
    assert ANCHOR_TIEBREAK_ORDER.index("senior") < ANCHOR_TIEBREAK_ORDER.index(
        "ippo_v8_ep160"
    )


# ---------------------------------------------------------------------------
# 3/4. Main H1 and NoCollab H1
# ---------------------------------------------------------------------------
def test_main_h1_pass_three_conditions():
    seeds = list(range(10))
    anchor = [100.0] * 10
    vrc = [80.0] * 10
    result = evaluate_main_h1(vrc, anchor, required_wins=7)
    assert result["status"] == "pass"
    assert result["wins"] == 10
    assert result["p_value"] < 0.05
    assert result["median_relative_improvement"] >= 0.05


def test_main_h1_fails_when_median_improvement_below_threshold():
    anchor = [100.0] * 10
    vrc = [99.0] * 10  # 1% improvement, wins 10/10, p tiny, but < 5%
    result = evaluate_main_h1(vrc, anchor, required_wins=7)
    assert result["status"] == "fail"
    assert result["median_relative_improvement"] < 0.05


def test_nocollab_h1_pass_requires_mean_negative():
    vrc = [80.0] * 10
    nocollab = [90.0] * 10
    result = evaluate_nocollab_h1(vrc, nocollab, required_wins=7)
    assert result["status"] == "pass"
    assert result["mean_difference_vrc_minus_nocollab"] < 0


def test_nocollab_h1_fails_on_positive_mean():
    vrc = [95.0] * 10
    nocollab = [80.0] * 10
    result = evaluate_nocollab_h1(vrc, nocollab, required_wins=7)
    assert result["status"] == "fail"


# ---------------------------------------------------------------------------
# 5. Paired cluster bootstrap
# ---------------------------------------------------------------------------
def test_paired_cluster_bootstrap_ratio_quantiles():
    rng = np.random.default_rng(123)
    k_v = list(rng.integers(5, 30, size=10))
    e_v = [1000] * 10
    k_a = [20] * 10
    e_a = [1000] * 10
    result = paired_cluster_bootstrap(
        k_v, e_v, k_a, e_a, statistic="ratio", b=100_000, seed=BOOTSTRAP_SEED
    )
    assert result["status"] == "ok"
    assert result["valid_resamples"] == 100_000
    assert result["lcb95"] <= result["ucb95"]
    assert abs(result["point"] - (sum(k_v) / 10000.0) / (200 / 10000.0)) < 0.05


def test_paired_cluster_bootstrap_invalid_when_denominator_zero():
    result = paired_cluster_bootstrap(
        [1, 2],
        [0, 0],
        [1, 1],
        [0, 0],
        statistic="ratio",
        b=100,
        seed=1,
    )
    assert result["status"] == "invalid"


def test_bootstrap_degenerate_constant_does_not_crash():
    result = paired_cluster_bootstrap(
        [50] * 8,
        [300] * 8,
        [50] * 8,
        [300] * 8,
        statistic="ratio",
        b=10_000,
        seed=BOOTSTRAP_SEED,
    )
    assert result["status"] == "ok"
    assert result["point"] == pytest.approx(1.0, abs=1e-9)


def test_bootstrap_consistent_with_gate_stats_single_method():
    events = [10, 12, 9, 11, 13, 8, 14, 10]
    exposures = [1000] * 8
    ours = cluster_bootstrap_pooled_rate(
        events, exposures, k=1000.0, b=2000, seed=20260804, alpha=0.05
    )
    lo, hi = gate_stats.bootstrap_ci(
        events, exposures, k=1000.0, b=2000, seed=20260804, alpha=0.10
    )
    assert abs(ours["ucb95"] - hi) < 1e-9
    assert abs(ours["lcb95"] - lo) < 1e-9


# ---------------------------------------------------------------------------
# 6/7/8. Secondary + safety gates
# ---------------------------------------------------------------------------
def test_fuel_gate_invalid_when_audit_not_pass():
    vrc = _runs(DEV_SEEDS, "vrc_full")
    anchor = _runs(DEV_SEEDS, "fixed")
    result = evaluate_secondary_gates(
        vrc, anchor, fuel_audit={"status": "blocked"}
    )
    assert result["fuel_intensity_l_per_100km"]["status"] == "invalid"


def test_fuel_gate_pass_when_audit_pass_and_delta_small():
    vrc = _runs(
        DEV_SEEDS, "vrc_full", fuel_intensity_l_per_100km=8.5
    )
    anchor = _runs(
        DEV_SEEDS, "fixed", fuel_intensity_l_per_100km=8.49
    )
    result = evaluate_secondary_gates(
        vrc, anchor, fuel_audit={"status": "pass"}
    )
    assert result["fuel_intensity_l_per_100km"]["status"] == "pass"


def test_travel_gate_bound():
    vrc = _runs(
        DEV_SEEDS, "vrc_full", avg_travel_time_s=300.5
    )
    anchor = _runs(DEV_SEEDS, "fixed", avg_travel_time_s=300.0)
    result = evaluate_secondary_gates(vrc, anchor, fuel_audit=None)
    assert result["avg_travel_time_s"]["status"] == "pass"
    vrc_bad = _runs(
        DEV_SEEDS, "vrc_full", avg_travel_time_s=302.0
    )
    result_bad = evaluate_secondary_gates(vrc_bad, anchor, fuel_audit=None)
    assert result_bad["avg_travel_time_s"]["status"] == "fail"


def test_throughput_lcb_gate():
    vrc = _runs(DEV_SEEDS, "vrc_full", arrived_count=49)
    anchor = _runs(DEV_SEEDS, "fixed", arrived_count=50)
    result = evaluate_secondary_gates(vrc, anchor, fuel_audit=None)
    assert result["throughput"]["status"] == "pass"
    vrc_low = _runs(DEV_SEEDS, "vrc_full", arrived_count=40)
    result_low = evaluate_secondary_gates(vrc_low, anchor, fuel_audit=None)
    assert result_low["throughput"]["status"] == "fail"


def test_end_waiting_zero_anchor_absolute_gate():
    vrc = _runs(
        DEV_SEEDS, "vrc_full", end_waiting_total_s=0.5
    )
    anchor = _runs(
        DEV_SEEDS, "fixed", end_waiting_total_s=0.0
    )
    result = evaluate_secondary_gates(vrc, anchor, fuel_audit=None)
    gate = result["end_waiting_per_departed"]
    assert gate["zero_anchor"] is True
    assert gate["status"] == "pass"
    assert gate["bound"] == 5.0


def test_end_queue_zero_anchor_absolute_gate():
    vrc = _runs(DEV_SEEDS, "vrc_full", end_queue_veh=0.01)
    anchor = _runs(DEV_SEEDS, "fixed", end_queue_veh=0.0)
    result = evaluate_secondary_gates(vrc, anchor, fuel_audit=None)
    gate = result["end_queue_veh"]
    assert gate["zero_anchor"] is True
    assert gate["status"] == "pass"
    assert gate["bound"] == 0.05


def test_safety_high_tier_rr_gate():
    vrc = _runs(
        DEV_SEEDS,
        "vrc_full",
        emergency_braking_event_count=125,
        passage_count=1250,
    )
    anchor = _runs(
        DEV_SEEDS,
        "fixed",
        emergency_braking_event_count=125,
        passage_count=1250,
    )
    result = evaluate_safety_gate(vrc, anchor)
    assert result["tier"] == "high"
    assert result["status"] == "pass"


def test_safety_low_tier_rd_gate():
    vrc = _runs(
        DEV_SEEDS,
        "vrc_full",
        emergency_braking_event_count=55,
        passage_count=1000,
    )
    anchor = _runs(
        DEV_SEEDS,
        "fixed",
        emergency_braking_event_count=50,
        passage_count=1000,
    )
    result = evaluate_safety_gate(vrc, anchor)
    assert result["tier"] == "low"
    assert result["status"] == "pass"


def test_safety_anchor_zero_uses_low_tier():
    vrc = _runs(
        DEV_SEEDS,
        "vrc_full",
        emergency_braking_event_count=8,
        passage_count=1000,
    )
    anchor = _runs(
        DEV_SEEDS,
        "fixed",
        emergency_braking_event_count=0,
        passage_count=1000,
    )
    result = evaluate_safety_gate(vrc, anchor)
    assert result["tier"] == "low"
    assert result["status"] == "pass"


def test_safety_exposure_unavailable_invalid():
    vrc = _runs(DEV_SEEDS, "vrc_full")
    for seed in DEV_SEEDS:
        vrc[seed]["availability"]["emergency_braking_event_count"] = "unavailable"
    anchor = _runs(DEV_SEEDS, "fixed")
    result = evaluate_safety_gate(vrc, anchor)
    assert result["status"] == "invalid"


# ---------------------------------------------------------------------------
# 9/13. Overall verdict semantics
# ---------------------------------------------------------------------------
def test_overall_invalid_propagates():
    vrc = _runs(DEV_SEEDS, "vrc_full")
    anchor = _runs(DEV_SEEDS, "fixed")
    secondary = evaluate_secondary_gates(
        vrc, anchor, fuel_audit={"status": "blocked"}
    )
    h1 = evaluate_main_h1(
        [per_seed_metric(vrc[s]) for s in DEV_SEEDS],
        [per_seed_metric(anchor[s]) for s in DEV_SEEDS],
    )
    nc = evaluate_nocollab_h1(
        [per_seed_metric(vrc[s]) for s in DEV_SEEDS],
        [per_seed_metric(vrc[s]) for s in DEV_SEEDS],
    )
    safety = evaluate_safety_gate(vrc, anchor)
    verdict = overall_verdict(
        h1=h1, nocollab=nc, secondary=secondary, safety=safety
    )
    assert verdict["status"] == "INVALID"


def test_overall_fail_when_gate_fails():
    vrc = _runs(DEV_SEEDS, "vrc_full", avg_travel_time_s=400.0)
    anchor = _runs(DEV_SEEDS, "fixed", avg_travel_time_s=300.0)
    secondary = evaluate_secondary_gates(
        vrc, anchor, fuel_audit={"status": "pass"}
    )
    assert secondary["avg_travel_time_s"]["status"] == "fail"
    h1 = evaluate_main_h1(
        [per_seed_metric(vrc[s]) for s in DEV_SEEDS],
        [per_seed_metric(anchor[s]) for s in DEV_SEEDS],
    )
    nc = evaluate_nocollab_h1(
        [per_seed_metric(vrc[s]) for s in DEV_SEEDS],
        [per_seed_metric(vrc[s]) for s in DEV_SEEDS],
    )
    safety = evaluate_safety_gate(vrc, anchor)
    verdict = overall_verdict(
        h1=h1, nocollab=nc, secondary=secondary, safety=safety
    )
    assert verdict["status"] == "FAIL"


# ---------------------------------------------------------------------------
# 10/11. Seed hard protection
# ---------------------------------------------------------------------------
def test_guard_rejects_final_seeds():
    with pytest.raises(SystemExit) as exc:
        _guard_dev_seeds([66501, 77501])
    assert "REFUSED" in str(exc.value)


def test_guard_accepts_dev_seeds():
    _guard_dev_seeds([66501, 66508])


def test_dev_rehearsal_rejects_final_seeds(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for method in ("fixed", "vrc_full", "vrc_nocollab"):
        for seed in (66501, 77501):
            (runs_dir / f"{method}_seed{seed}.json").write_text("{}")
    wiring = tmp_path / "wiring.json"
    wiring.write_text(json.dumps({"methods": {}}))
    fuel = tmp_path / "fuel.json"
    fuel.write_text(json.dumps({"status": "pass"}))
    anchor = tmp_path / "anchor.json"
    anchor.write_text(json.dumps({"selected": "fixed"}))
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "dev-rehearsal",
                "--runs-dir",
                str(runs_dir),
                "--wiring-audit",
                str(wiring),
                "--fuel-audit",
                str(fuel),
                "--selected-anchor",
                str(anchor),
                "--seeds",
                "66501,77501",
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
    assert "REFUSED" in str(exc.value)


def test_final_mode_requires_allow_final(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for method in ("fixed", "vrc_full", "vrc_nocollab"):
        for seed in (66501, 66502):
            (runs_dir / f"{method}_seed{seed}.json").write_text("{}")
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "evaluate-gates",
                "--runs-dir",
                str(runs_dir),
                "--anchor",
                "fixed",
                "--seeds",
                "66501-66502",
                "--mode",
                "final",
                "--output",
                str(tmp_path / "gates.json"),
            ]
        )
    assert "REFUSED" in str(exc.value)


# ---------------------------------------------------------------------------
# normalize-runs / row flattening
# ---------------------------------------------------------------------------
def test_row_to_unified_maps_fuel_alias():
    row = {
        "method": "fixed",
        "seed": 66501,
        "status": "complete",
        "official_metrics": {
            "fuel_intensity_L_per_100km": 8.5,
            "passage_count": 10,
            "emergency_braking_event_count": 2,
            "departed_count": 100,
            "all_waiting_total_s": 1.0,
            "unfinished_waiting_total_s": 0.1,
            "end_waiting_total_s": 1.0,
            "end_queue_veh": 0.5,
            "avg_travel_time_s": 10.0,
            "avg_waiting_time_s": 2.0,
            "avg_queue_length_veh": 1.0,
            "arrived_count": 5,
            "simulation_duration_s": 300.0,
            "ai_frame_interval_seconds": 1.0,
        },
    }
    unified = row_to_unified(row)
    normalized = normalize(unified)
    assert normalized["valid"] is True
    assert normalized["fuel_intensity_l_per_100km"] == 8.5


def test_normalize_runs_cli(tmp_path):
    raw = tmp_path / "raw_fixed.json"
    raw.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "method": "fixed",
                        "seed": 66501,
                        "status": "complete",
                        "official_metrics": {
                            "fuel_intensity_L_per_100km": 8.5,
                            "passage_count": 10,
                            "emergency_braking_event_count": 2,
                            "departed_count": 100,
                            "trip_records": 100,
                            "all_waiting_total_s": 1.0,
                            "unfinished_waiting_total_s": 0.1,
                            "end_waiting_total_s": 1.0,
                            "end_queue_veh": 0.5,
                            "avg_travel_time_s": 10.0,
                            "avg_waiting_time_s": 2.0,
                            "avg_queue_length_veh": 1.0,
                            "arrived_count": 5,
                            "simulation_duration_s": 300.0,
                            "ai_frame_interval_seconds": 1.0,
                        },
                    }
                ]
            }
        )
    )
    out_dir = tmp_path / "runs"
    main(
        [
            "normalize-runs",
            "--inputs",
            str(raw),
            "--out-dir",
            str(out_dir),
            "--seeds",
            "66501",
        ]
    )
    assert (out_dir / "fixed_seed66501.json").exists()
    loaded = json.loads((out_dir / "fixed_seed66501.json").read_text())
    assert loaded["valid"] is True


# ---------------------------------------------------------------------------
# M0 audit assembly
# ---------------------------------------------------------------------------
def test_audit_m0_fuel_blocks(tmp_path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for method in ("fixed", "vrc_full", "vrc_nocollab"):
        for seed in (66501, 66502):
            path = runs_dir / f"{method}_seed{seed}.json"
            path.write_text(json.dumps(_run(seed, method)))
    wiring = {"methods": {m: {"status": "ok"} for m in ("fixed", "vrc_full", "vrc_nocollab")}}
    fuel = {"status": "blocked", "decision_required": True}
    result = audit_m0(
        runs_dir=runs_dir,
        wiring=wiring,
        fuel_audit=fuel,
        methods=("fixed", "vrc_full", "vrc_nocollab"),
        seeds=(66501, 66502),
    )
    assert result["status"] == "fail"
    assert result["checks"]["fuel_four_checks"] is False


def test_audit_m0_reports_wiring_problems_without_crashing(tmp_path):
    """wiring_problems must be computed even when some methods are not ok."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for method in ("fixed", "vrc_full"):
        for seed in (66501, 66502):
            path = runs_dir / f"{method}_seed{seed}.json"
            path.write_text(json.dumps(_run(seed, method)))
    wiring = {
        "methods": {
            "fixed": {"status": "ok"},
            "vrc_full": {"status": "needs_fix"},
        }
    }
    fuel = {"status": "blocked", "decision_required": True}
    result = audit_m0(
        runs_dir=runs_dir,
        wiring=wiring,
        fuel_audit=fuel,
        methods=("fixed", "vrc_full"),
        seeds=(66501, 66502),
    )
    assert result["status"] == "fail"
    assert any("needs_fix" in item for item in result["wiring_problems"])
    assert result["checks"]["wiring"] is False
