"""Unit tests for algorithms/coslight/vrc_integration_audit.py (plan Task 3.2).

Fake gate reports / timing audit / freeze record / training manifest JSON and
a fake checkpoint file in a tmp dir; assert the eight audit items, hash
computations, and pending degradation for missing Step B inputs.
"""

import hashlib
import json
from pathlib import Path

import pytest

from algorithms.coslight import vrc_integration_audit as audit
from algorithms.v2x.config import V2XConfig
from algorithms.v2x.entities import resolve_v2x_enabled
from algorithms.v2x.messages import stable_hash01

GATE_NAMES = audit.GATE_NAMES


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _gate_report(step: str) -> dict:
    return {
        "checkpoint": f"{step}.pt",
        "gates": {
            name: {"value": 0.5 if name == "argmax_flip" else 0.0, "pass": True}
            for name in GATE_NAMES
        },
        "step_a_pass": True,
    }


def _fake_inputs(tmp_path: Path) -> dict:
    checkpoint = tmp_path / "final.pt"
    checkpoint.write_bytes(b"fake-checkpoint-bytes-0123456789")
    ckpt_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    train = tmp_path / "training_manifest.json"
    _write_json(
        train,
        {
            "ai_frame_interval": 1.0,
            "step_length": 0.1,
            "v2x_config": {
                "penetration_rate": 0.6,
                "default_latency_ms": 100.0,
                "latency_jitter_ms": 50.0,
                "drop_rate": 0.05,
                "spat_interval_s": 5.0,
                "capability_seed": 123,
                "network_seed": 456,
            },
        },
    )
    gate_a = tmp_path / "gate_a.json"
    gate_b = tmp_path / "gate_b.json"
    _write_json(gate_a, _gate_report("step_a"))
    _write_json(gate_b, _gate_report("step_b"))
    timing = tmp_path / "timing_audit.json"
    _write_json(
        timing,
        {
            "capability_seed": 123,
            "network_seed": 456,
            "per_seed": {
                "66501": {
                    "first_publish_times": [0.0, 5.0, 10.0],
                    "first_spat_delivered_at": 0.1,
                    "decision_moments": [5.0, 10.0],
                    "candidate_cardinality_mean": 17.0,
                    "age_mean": 0.3,
                    "delay_mean": 0.05,
                    "ttl_s": 10.0,
                    "delivered_at_behavior": "delivered_at stamped at hub delivery",
                }
            },
        },
    )
    freeze = tmp_path / "step_b_freeze.json"
    _write_json(
        freeze,
        {
            "pressure_prior_scale": 0.5,
            "top_k": 5,
            "checkpoint_path": str(checkpoint),
            "checkpoint_hash": ckpt_hash,
            "v2x_config_hash": "unused-in-audit",
        },
    )
    return {
        "checkpoint": checkpoint,
        "checkpoint_hash": ckpt_hash,
        "train_config": train,
        "gate_a": gate_a,
        "gate_b": gate_b,
        "timing_audit": timing,
        "freeze": freeze,
    }


def _build(tmp_path: Path, **kwargs):
    paths = _fake_inputs(tmp_path)
    return audit.build_audit(
        train_config_path=paths["train_config"],
        gate_report_step_a=paths["gate_a"],
        gate_report_step_b=paths["gate_b"],
        timing_audit_path=paths["timing_audit"],
        freeze_record_path=paths["freeze"],
        **kwargs,
    )


def _by_key(report: dict) -> dict:
    return {item["key"]: item for item in report["items"]}


def test_all_inputs_missing_degrades_to_pending(tmp_path):
    """No Step B artifacts, no seeds, no CLI overrides -> all pending, no crash."""
    missing = tmp_path / "missing"
    report = audit.build_audit(
        train_config_path=missing / "train.json",
        gate_report_step_a=missing / "gate_a.json",
        gate_report_step_b=missing / "gate_b.json",
        timing_audit_path=missing / "timing.json",
        freeze_record_path=missing / "freeze.json",
    )
    items = _by_key(report)
    assert list(items) == [
        "ai_frame_interval_seconds",
        "step_length",
        "first_publish_time",
        "capability_hash",
        "v2x_config_hash",
        "delivered_at_ttl",
        "freeze_record",
        "structural_gates",
    ]
    for key, item in items.items():
        assert item["status"] in ("pending", "pass")
        assert set(item) == {"key", "expected", "actual", "status", "note"}
    assert items["ai_frame_interval_seconds"]["status"] == "pending"
    assert items["step_length"]["status"] == "pending"
    assert items["first_publish_time"]["status"] == "pending"
    assert items["capability_hash"]["status"] == "pending"
    assert items["v2x_config_hash"]["status"] == "pending"
    assert items["delivered_at_ttl"]["status"] == "pending"
    assert items["freeze_record"]["status"] == "pending"
    assert items["structural_gates"]["status"] == "pending"
    assert report["summary"] == {
        "pass": 0,
        "pending": 8,
        "fail": 0,
        "overall": "pending",
    }


def test_full_audit_passes_with_fake_inputs(tmp_path):
    report = _build(tmp_path, capability_seed=123, network_seed=456, vehicle_id="veh_1")
    items = _by_key(report)

    # 1/2: effective simulation config from training manifest
    assert items["ai_frame_interval_seconds"]["actual"] == 1.0
    assert items["ai_frame_interval_seconds"]["status"] == "pass"
    assert items["step_length"]["actual"] == 0.1
    assert items["step_length"]["status"] == "pass"

    # 3: publish phase / first-message timestamps from timing_audit
    first = items["first_publish_time"]
    assert first["status"] == "pass"
    assert "first_publish_times" in json.dumps(first["actual"])

    # 4: capability hash string = sha256("{seed}|capability|{vehicle_id}")
    cap = items["capability_hash"]
    assert cap["status"] == "pass"
    expected_cap_hex = hashlib.sha256(b"123|capability|veh_1").hexdigest()
    assert cap["actual"]["hash"] == f"sha256:{expected_cap_hex}"
    assert cap["actual"]["formula"] == "123|capability|veh_1"

    # 5: V2X config hash = sha256(canonical V2XConfig.to_dict())
    cfg_hash = items["v2x_config_hash"]
    assert cfg_hash["status"] == "pass"
    expected_cfg = V2XConfig(
        penetration_rate=0.6,
        capability_seed=123,
        network_seed=456,
        default_latency_ms=100.0,
        latency_jitter_ms=50.0,
        drop_rate=0.05,
        spat_interval_s=5.0,
    )
    expected_canonical = json.dumps(
        expected_cfg.to_dict(), sort_keys=True, separators=(",", ":")
    )
    expected_cfg_hex = hashlib.sha256(expected_canonical.encode()).hexdigest()
    assert cfg_hash["actual"]["hash"] == f"sha256:{expected_cfg_hex}"

    # 6: delivered_at/TTL from Task 2.1 tests + timing_audit
    ttl = items["delivered_at_ttl"]
    assert ttl["status"] == "pass"
    assert len(ttl["actual"]["reference_tests"]) == len(audit.TTL_REFERENCE_TESTS)
    assert "age_mean" in json.dumps(ttl["actual"]["timing_fields"])

    # 7: pressure_prior_scale / K / checkpoint hash from freeze record
    freeze = items["freeze_record"]
    assert freeze["status"] == "pass"
    assert freeze["actual"]["pressure_prior_scale"] == 0.5
    assert freeze["actual"]["top_k"] == 5
    assert freeze["actual"]["checkpoint_hash"] == _fake_inputs(tmp_path)["checkpoint_hash"]

    # 8: six structural gates + report paths
    gates = items["structural_gates"]
    assert gates["status"] == "pass"
    assert set(gates["actual"]["step_a"]["gates"]) == set(GATE_NAMES)
    assert set(gates["actual"]["step_b"]["gates"]) == set(GATE_NAMES)
    assert gates["actual"]["step_a"]["path"].endswith("gate_a.json")
    assert gates["actual"]["step_b"]["path"].endswith("gate_b.json")

    assert report["summary"]["pass"] == 8
    assert report["summary"]["overall"] == "pass"


def test_capability_hash_matches_entities_namespace():
    result = audit.capability_hash(7, "veh_1")
    formula = "7|capability|veh_1"
    assert result["formula"] == formula
    assert result["hex"] == hashlib.sha256(formula.encode()).hexdigest()
    assert result["score"] == stable_hash01(formula)
    assert result["score_matches_stable_hash01"] is True
    # resolve_v2x_enabled must gate on exactly this namespace.
    cfg = V2XConfig(penetration_rate=0.5, capability_seed=7)
    enabled = resolve_v2x_enabled(
        vehicle_id="veh_1",
        vehicle_class="passenger",
        explicit=None,
        type_v2x=None,
        config=cfg,
    )
    assert enabled == (result["score"] < 0.5)


def test_v2x_config_hash_uses_to_dict_canonical():
    result = audit.v2x_config_hash(
        123,
        456,
        penetration_rate=0.6,
        default_latency_ms=100.0,
        latency_jitter_ms=50.0,
        drop_rate=0.05,
        spat_interval_s=5.0,
    )
    expected = V2XConfig(
        penetration_rate=0.6,
        capability_seed=123,
        network_seed=456,
        default_latency_ms=100.0,
        latency_jitter_ms=50.0,
        drop_rate=0.05,
        spat_interval_s=5.0,
    )
    canonical = json.dumps(expected.to_dict(), sort_keys=True, separators=(",", ":"))
    assert result["hex"] == hashlib.sha256(canonical.encode()).hexdigest()
    assert result["config"] == expected.to_dict()


def test_mismatch_marks_fail(tmp_path):
    paths = _fake_inputs(tmp_path)
    _write_json(
        paths["train_config"],
        {
            "ai_frame_interval": 2.0,  # wrong
            "step_length": 0.05,  # wrong
        },
    )
    report = audit.build_audit(
        train_config_path=paths["train_config"],
        gate_report_step_a=paths["gate_a"],
        gate_report_step_b=paths["gate_b"],
        timing_audit_path=paths["timing_audit"],
        freeze_record_path=paths["freeze"],
        capability_seed=123,
        network_seed=456,
    )
    items = _by_key(report)
    assert items["ai_frame_interval_seconds"]["status"] == "fail"
    assert items["step_length"]["status"] == "fail"
    assert report["summary"]["fail"] >= 2
    assert report["summary"]["overall"] == "fail"


def test_cli_writes_output(tmp_path, capsys):
    paths = _fake_inputs(tmp_path)
    out = tmp_path / "out" / "integration_audit.json"
    rc = audit.main(
        [
            "--output", str(out),
            "--train-config", str(paths["train_config"]),
            "--gate-report-step-a", str(paths["gate_a"]),
            "--gate-report-step-b", str(paths["gate_b"]),
            "--timing-audit", str(paths["timing_audit"]),
            "--freeze-record", str(paths["freeze"]),
            "--capability-seed", "123",
            "--network-seed", "456",
            "--vehicle-id", "veh_1",
        ]
    )
    assert rc == 0
    assert out.is_file()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert len(report["items"]) == 8
    assert report["summary"]["overall"] == "pass"
    captured = capsys.readouterr().out
    assert '"output"' in captured


def test_gate_step_b_pending_when_only_step_a(tmp_path):
    paths = _fake_inputs(tmp_path)
    report = audit.build_audit(
        train_config_path=paths["train_config"],
        gate_report_step_a=paths["gate_a"],
        gate_report_step_b=tmp_path / "not_there.json",
        timing_audit_path=paths["timing_audit"],
        freeze_record_path=paths["freeze"],
        capability_seed=123,
        network_seed=456,
    )
    gates = _by_key(report)["structural_gates"]
    assert gates["status"] == "pending"
    assert "Step B gate report" in gates["note"]
    assert gates["actual"]["step_a"]["present"] is True
    assert gates["actual"]["step_b"]["present"] is False


def test_freeze_checkpoint_hash_mismatch_fails(tmp_path):
    paths = _fake_inputs(tmp_path)
    _write_json(
        paths["freeze"],
        {
            "pressure_prior_scale": 0.5,
            "top_k": 5,
            "checkpoint_path": str(paths["checkpoint"]),
            "checkpoint_hash": "0" * 64,  # wrong
        },
    )
    report = audit.build_audit(
        train_config_path=paths["train_config"],
        gate_report_step_a=paths["gate_a"],
        gate_report_step_b=paths["gate_b"],
        timing_audit_path=paths["timing_audit"],
        freeze_record_path=paths["freeze"],
        capability_seed=123,
        network_seed=456,
    )
    freeze = _by_key(report)["freeze_record"]
    assert freeze["status"] == "fail"
    assert "MISMATCH" in freeze["note"]


def test_seeds_optional_when_recorded_in_manifest(tmp_path):
    """capability/network seeds can come from the training manifest v2x_config."""
    paths = _fake_inputs(tmp_path)
    report = audit.build_audit(
        train_config_path=paths["train_config"],
        gate_report_step_a=paths["gate_a"],
        gate_report_step_b=paths["gate_b"],
        timing_audit_path=paths["timing_audit"],
        freeze_record_path=paths["freeze"],
    )
    items = _by_key(report)
    assert items["capability_hash"]["status"] == "pass"
    assert items["v2x_config_hash"]["status"] == "pass"
    assert items["capability_hash"]["actual"]["formula"] == "123|capability|veh_1"
