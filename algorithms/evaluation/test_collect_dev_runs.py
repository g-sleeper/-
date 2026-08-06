"""Tests for collect_dev_runs.py (Task E helper, TDD)."""

from __future__ import annotations

import json

import pytest

from algorithms.evaluation.collect_dev_runs import collect_one_file, main


def _metrics(seed: int, *, fuel: float | None = 14.6) -> dict:
    return {
        "all_waiting_total_s": 100.0,
        "unfinished_waiting_total_s": 5.0,
        "departed_count": 837,
        "end_waiting_total_s": 100.0,
        "end_queue_veh": 0.2,
        "avg_travel_time_s": 148.0,
        "avg_waiting_time_s": 18.0,
        "avg_queue_length_veh": 0.1,
        "arrived_count": 78,
        "simulation_duration_s": 300.0,
        "emergency_braking_event_count": 700,
        "passage_count": 714,
        "ai_frame_interval_seconds": 1.0,
        "fuel_intensity_l_per_100km": fuel,
        "departed": 837,
        "arrived": 78,
        "trip_records": 837,
        "fuel_mg": 1_000_000,
        "hard_braking": 700,
        "throughput_veh_per_h": 936.0,
    }


def _maxpressure_raw(seed: int = 66501) -> dict:
    return {
        "config": {},
        "runs": [
            {
                "status": "complete",
                "method": "fixed",
                "seed": seed,
                "session_id": f"s{seed}",
                "elapsed_s": 150.0,
                "departed": 837,
                "arrived": 78,
                "official_metrics": _metrics(seed),
            }
        ],
    }


def _mappo_raw(seed: int = 66501) -> dict:
    return {
        "label": "cooperative_mappo_ep160",
        "runs": [
            {
                "status": "complete",
                "seed": seed,
                "session_id": f"s{seed}",
                "elapsed_s": 150.0,
                "departed": 837,
                "official_metrics": _metrics(seed),
            }
        ],
    }


def _ippo_raw(seed: int = 66501) -> dict:
    return {
        "model": "/checkpoint.pt",
        "details": [
            {
                "seed": seed,
                "state": "COMPLETED",
                "departed": 837,
                "arrived": 78,
                "elapsed": 150.0,
                "official_metrics": _metrics(seed),
            }
        ],
    }


def test_collect_maxpressure_method_label(tmp_path):
    src = tmp_path / "raw_fixed.json"
    src.write_text(json.dumps(_maxpressure_raw()), encoding="utf-8")
    out = tmp_path / "runs"
    summary = collect_one_file(src, "fixed", out, seeds=[66501])
    assert summary["valid"] == 1 and summary["invalid"] == 0
    path = out / "fixed_seed66501.json"
    assert path.exists()
    norm = json.loads(path.read_text(encoding="utf-8"))
    assert norm["method"] == "fixed"
    assert norm["seed"] == 66501
    assert norm["valid"] is True


def test_collect_mappo_injects_method_label(tmp_path):
    src = tmp_path / "raw_mappo.json"
    src.write_text(json.dumps(_mappo_raw()), encoding="utf-8")
    out = tmp_path / "runs"
    summary = collect_one_file(
        src, "mappo_cooperative_ep160", out, seeds=[66501]
    )
    assert summary["valid"] == 1 and summary["invalid"] == 0
    norm = json.loads(
        (out / "mappo_cooperative_ep160_seed66501.json").read_text(
            encoding="utf-8"
        )
    )
    assert norm["method"] == "mappo_cooperative_ep160"
    assert norm["valid"] is True


def test_collect_ippo_maps_state_to_status(tmp_path):
    src = tmp_path / "raw_ippo.json"
    src.write_text(json.dumps(_ippo_raw()), encoding="utf-8")
    out = tmp_path / "runs"
    summary = collect_one_file(src, "ippo_v8_ep160", out, seeds=[66501])
    assert summary["valid"] == 1 and summary["invalid"] == 0
    norm = json.loads(
        (out / "ippo_v8_ep160_seed66501.json").read_text(encoding="utf-8")
    )
    assert norm["method"] == "ippo_v8_ep160"
    assert norm["valid"] is True


def test_collect_skips_non_complete_rows(tmp_path):
    raw = _maxpressure_raw()
    raw["runs"][0]["status"] = "failed"
    src = tmp_path / "raw_fixed.json"
    src.write_text(json.dumps(raw), encoding="utf-8")
    out = tmp_path / "runs"
    summary = collect_one_file(src, "fixed", out, seeds=[66501])
    assert summary["valid"] == 0 and summary["invalid"] == 0
    assert summary["skipped"] == 1
    assert not (out / "fixed_seed66501.json").exists()


def test_collect_marks_invalid_run_without_output(tmp_path):
    raw = _mappo_raw()
    del raw["runs"][0]["official_metrics"]["all_waiting_total_s"]
    src = tmp_path / "raw_mappo.json"
    src.write_text(json.dumps(raw), encoding="utf-8")
    out = tmp_path / "runs"
    summary = collect_one_file(
        src, "mappo_cooperative_ep160", out, seeds=[66501]
    )
    assert summary["valid"] == 0 and summary["invalid"] == 1
    assert not (out / "mappo_cooperative_ep160_seed66501.json").exists()
    assert summary["invalid_reasons"]


def test_collect_refuses_final_seeds(tmp_path):
    src = tmp_path / "raw_fixed.json"
    src.write_text(json.dumps(_maxpressure_raw(seed=77501)), encoding="utf-8")
    out = tmp_path / "runs"
    with pytest.raises(SystemExit) as exc:
        collect_one_file(src, "fixed", out, seeds=[77501])
    assert exc.value.code == "REFUSED_FINAL_SEED"


def test_main_writes_all_methods(tmp_path):
    for name, method, raw in (
        ("raw_fixed.json", "fixed", _maxpressure_raw()),
        ("raw_senior.json", "senior", _maxpressure_raw(seed=66502)),
        ("raw_ippo.json", "ippo_v8_ep160", _ippo_raw(seed=66503)),
        ("raw_mappo.json", "mappo_cooperative_ep160", _mappo_raw(seed=66504)),
    ):
        (tmp_path / name).write_text(json.dumps(raw), encoding="utf-8")
    out = tmp_path / "runs"
    argv = ["--out-dir", str(out), "--seeds", "66501-66508"]
    for name, method in (
        ("raw_fixed.json", "fixed"),
        ("raw_senior.json", "senior"),
        ("raw_ippo.json", "ippo_v8_ep160"),
        ("raw_mappo.json", "mappo_cooperative_ep160"),
    ):
        argv += ["--input", str(tmp_path / name), "--method", method]
    main(argv)
    assert (out / "fixed_seed66501.json").exists()
    assert (out / "senior_seed66502.json").exists()
    assert (out / "ippo_v8_ep160_seed66503.json").exists()
    assert (out / "mappo_cooperative_ep160_seed66504.json").exists()
