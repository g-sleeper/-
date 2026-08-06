"""Unit tests for algorithms/coslight/vrc_timing_audit.py (plan Task 2.4 Step 2).

Synthetic real-like probe npz only: no SUMO, no checkpoint, no torch.  The
fixture builds a deterministic 4-intersection / 6-decision-moment probe log
with cold start, fresh/stale/dropped SPaT patterns so every statistic and the
delivery/publish inference have hand-computed expected values.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from algorithms.coslight import vrc_timing_audit as audit

AGENTS = 4
OBS_DIM = 8
ACT_DIM = 2
PHASE_FEATURES = 8
MSG_FEATURE_DIM = 14

# decision 0 (t=5): cold start (no SPaT delivered yet).
# decision 1 (t=20): sources 0/1/2 deliver fresh; source 3 still absent.
# decisions 2..5 (t=35+): all sources deliver; source 2 is STALE (age 1.0).
# Per source: (age_norm, delay_norm) | None when not delivered yet.
FIRST_DELIVERY = {
    0: (0.50, 0.10),
    1: (0.25, 0.05),
    2: (0.80, 0.20),
    3: None,
}
STEADY_STATE = {
    0: (0.50, 0.10),
    1: (0.80, 0.00),
    2: (1.00, 0.20),  # stale: delivered, age_norm clamped -> not a candidate
    3: (0.25, 0.05),
}


def _probe_data(
    time_steps: int = 6,
    *,
    first_delivery=None,
    steady_state=None,
    cold_only: bool = False,
) -> dict:
    """Build a Task 1.2 probe npz payload with the fixture patterns."""
    first_delivery = FIRST_DELIVERY if first_delivery is None else first_delivery
    steady_state = STEADY_STATE if steady_state is None else steady_state
    sim_time = np.array([5.0, 20.0, 35.0, 50.0, 65.0, 80.0], dtype=np.float64)[
        :time_steps
    ]
    candidate = np.zeros((time_steps, AGENTS, AGENTS), dtype=bool)
    age = np.zeros((time_steps, AGENTS, AGENTS), dtype=np.float32)
    delay = np.zeros((time_steps, AGENTS, AGENTS), dtype=np.float32)

    def apply(decision_idx: int, pattern: dict) -> None:
        for source, values in pattern.items():
            if values is None:
                continue
            age_value, delay_value = values
            for receiver in range(AGENTS):
                if receiver == source:
                    continue
                age[decision_idx, receiver, source] = age_value
                delay[decision_idx, receiver, source] = delay_value
                if age_value < 1.0:  # fresh -> candidate (real-mode semantics)
                    candidate[decision_idx, receiver, source] = True

    if time_steps > 1 and not cold_only:
        apply(1, first_delivery)
        for decision_idx in range(2, time_steps):
            apply(decision_idx, steady_state)

    return {
        "simulation_time": sim_time,
        "observations": np.zeros((time_steps, AGENTS, OBS_DIM), dtype=np.float32),
        "valid_counts": np.full((time_steps, AGENTS), ACT_DIM, dtype=np.int64),
        "action_masks": np.ones((time_steps, AGENTS, ACT_DIM), dtype=bool),
        "phase_features": np.zeros(
            (time_steps, AGENTS, ACT_DIM, PHASE_FEATURES), dtype=np.float32
        ),
        "candidate_mask": candidate,
        "message_features": np.zeros(
            (time_steps, AGENTS, AGENTS, MSG_FEATURE_DIM), dtype=np.float32
        ),
        "message_age": age,
        "message_delay": delay,
        "actions": np.zeros((time_steps, AGENTS), dtype=np.int64),
    }


def _audit(data: dict, **kwargs) -> dict:
    return audit.audit_seed(
        data, ttl=kwargs.pop("ttl", 10.0), seed="66501", probe_path="fake.npz",
        **kwargs,
    )


def test_cold_start_and_cardinality_distribution():
    result = _audit(_probe_data())
    card = result["candidate_cardinality"]
    # First decision: no SPaT delivered -> |C_i| = 0 for every agent.
    assert result["cardinality_by_decision"][0]["nonempty_fraction"] == 0.0
    assert card["first_decision_mean"] == 0.0
    # Later decisions: t=20 mean 2.25, t>=35 mean 2.25 -> nonfirst mean 2.25.
    assert card["nonfirst_mean"] == pytest.approx(2.25)
    assert card["nonfirst_min"] == 2
    assert card["nonfirst_max"] == 3
    # Overall: (0*4 + 2.25*4 + 2.25*16) / 24 = 1.875.
    assert card["mean"] == pytest.approx(1.875)
    assert card["min"] == 0
    assert card["max"] == 3
    assert result["decision_times"] == [5.0, 20.0, 35.0, 50.0, 65.0, 80.0]
    assert result["num_decision_moments"] == 6


def test_nonempty_fraction_and_pass_assertion():
    result = _audit(_probe_data())
    # Non-empty rows: 0 at t=5, 4 at t=20, 4 each at t>=35 -> 20/24.
    assert result["nonempty_candidate_row_fraction"] == pytest.approx(20 / 24, abs=1e-6)
    assert result["nonempty_decision_fraction"] == pytest.approx(5 / 6, abs=1e-6)
    assert result["nonempty_candidate_row_fraction_pass"] is True
    assert result["pass"] is True

    # Cold-start-only log: no candidate ever -> FAIL.
    failed = _audit(_probe_data(cold_only=True))
    assert failed["nonempty_candidate_row_fraction"] == 0.0
    assert failed["pass"] is False
    assert failed["nonempty_candidate_row_fraction_pass"] is False
    assert failed["first_delivered_at"] is None
    assert failed["cold_start_inferred"] == "none"


def test_age_delay_statistics():
    result = _audit(_probe_data())
    age = result["age_norm"]
    delay = result["delay_norm"]
    # Evidence entries: 9 (t=20) + 4*12 (t>=35) = 57.
    assert age["count"] == 57
    assert delay["count"] == 57
    # Counts: 0.25 x15, 0.5 x15, 0.8 x15, 1.0 x12 -> mean 35.25/57.
    assert age["mean"] == pytest.approx(35.25 / 57, abs=1e-6)
    assert age["quantiles"]["0"] == pytest.approx(0.25)
    assert age["quantiles"]["0.25"] == pytest.approx(0.25)
    assert age["quantiles"]["0.5"] == pytest.approx(0.5)
    assert age["quantiles"]["0.75"] == pytest.approx(0.8)
    assert age["quantiles"]["0.9"] == pytest.approx(1.0)
    assert age["quantiles"]["1"] == pytest.approx(1.0)
    # Delay counts: 0.0 x12, 0.05 x15, 0.1 x15, 0.2 x15 -> mean 5.25/57.
    assert delay["mean"] == pytest.approx(5.25 / 57, abs=1e-6)
    assert delay["quantiles"]["0.25"] == pytest.approx(0.05)
    assert delay["quantiles"]["0.5"] == pytest.approx(0.1)
    assert delay["quantiles"]["0.75"] == pytest.approx(0.2)
    # Only the stale source (source 2 at t>=35) has age_norm == 1.0.
    assert result["stale_fraction"] == pytest.approx(12 / 57, abs=1e-6)


def test_delivery_publish_inference_and_cold_start():
    result = _audit(_probe_data())
    # Source 2 @ t=20: delivered = 20 - 0.8*10 = 12, publish = 12 - 0.2*10 = 10.
    assert result["first_seen_at"] == 20.0
    assert result["first_delivered_at"] == pytest.approx(12.0)
    assert result["first_delivered_exact"] is True
    assert result["first_publish_at"] == pytest.approx(10.0)
    assert result["first_publish_exact"] is True
    assert result["cold_start_duration_s"] == pytest.approx(12.0)
    assert result["cold_start_inferred"] == "exact"

    per_source = result["per_source_first"]
    assert per_source["0"]["first_delivered_at"] == pytest.approx(15.0)
    assert per_source["0"]["first_publish_at"] == pytest.approx(14.0)
    assert per_source["1"]["first_delivered_at"] == pytest.approx(17.5)
    assert per_source["1"]["first_publish_at"] == pytest.approx(17.0)
    assert per_source["2"]["first_delivered_at"] == pytest.approx(12.0)
    assert per_source["2"]["first_publish_at"] == pytest.approx(10.0)
    # Source 3 first appears at t=35 (fresh, age 0.25): delivered =
    # 35 - 0.25*10 = 32.5, publish = 32.5 - 0.05*10 = 32.0.
    assert per_source["3"]["first_seen_at"] == 35.0
    assert per_source["3"]["first_delivered_at"] == pytest.approx(32.5)
    assert per_source["3"]["first_delivered_exact"] is True
    assert per_source["3"]["first_publish_at"] == pytest.approx(32.0)
    assert per_source["3"]["first_publish_exact"] is True


def test_stale_first_seen_yields_upper_bound():
    """A source whose first evidence is already age-clamped gives only bounds."""
    first = dict(FIRST_DELIVERY)
    first[2] = (1.0, 0.2)  # source 2 stale already at first appearance (t=20)
    result = _audit(_probe_data(first_delivery=first))
    per = result["per_source_first"]
    # Source 2: delivered_at <= 20 - 1.0*10 = 10 (upper bound, not exact).
    assert per["2"]["first_seen_at"] == 20.0
    assert per["2"]["first_delivered_at"] == pytest.approx(10.0)
    assert per["2"]["first_delivered_exact"] is False
    assert per["2"]["first_publish_at"] == pytest.approx(8.0)
    assert per["2"]["first_publish_exact"] is False
    # Global minimum is now the stale bound -> cold start reported as bound.
    assert result["first_delivered_at"] == pytest.approx(10.0)
    assert result["first_delivered_exact"] is False
    assert result["first_publish_at"] == pytest.approx(8.0)
    assert result["first_publish_exact"] is False
    assert result["cold_start_duration_s"] == pytest.approx(10.0)
    assert result["cold_start_inferred"] == "upper_bound"


def test_ttl_rescales_inferred_times():
    result = _audit(_probe_data(), ttl=5.0)
    # Source 2 @ t=20: delivered = 20 - 0.8*5 = 16, publish = 16 - 0.2*5 = 15.
    assert result["first_delivered_at"] == pytest.approx(16.0)
    assert result["first_publish_at"] == pytest.approx(15.0)
    assert result["cold_start_duration_s"] == pytest.approx(16.0)


def test_cli_roundtrip_writes_manifest_fields(tmp_path):
    np.savez_compressed(tmp_path / "probe_log_66501.npz", **_probe_data())
    output = tmp_path / "nested" / "timing_audit.json"
    code = audit.main(
        [
            "--probe-log", str(tmp_path),
            "--output", str(output),
            "--ttl", "10.0",
            "--capability-seed", "67501",
            "--network-seed", "67501",
        ]
    )
    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["schema"] == "coslight.vrc.timing_audit.v1"
    assert report["seeds"] == ["66501"]
    assert report["num_seeds"] == 1
    assert report["pass"] is True
    # Pre-registration 4.6 manifest derivation record.
    assert report["capability_seed"] == 67501
    assert report["network_seed"] == 67501
    assert report["ttl_s"] == 10.0
    entry = report["per_seed"]["66501"]
    for key in (
        "decision_times",
        "candidate_cardinality",
        "cardinality_by_decision",
        "nonempty_candidate_row_fraction",
        "nonempty_candidate_row_fraction_pass",
        "age_norm",
        "delay_norm",
        "first_seen_at",
        "first_delivered_at",
        "first_publish_at",
        "cold_start_duration_s",
        "per_source_first",
        "pass",
    ):
        assert key in entry


def test_seeds_fallback_to_environment(monkeypatch, tmp_path):
    np.savez_compressed(tmp_path / "probe_log_66501.npz", **_probe_data())
    monkeypatch.setenv("COSLIGHT_V2X_CAPABILITY_SEED", "67501")
    monkeypatch.setenv("COSLIGHT_V2X_NETWORK_SEED", "67502")
    report = audit.build_audit(tmp_path, ttl=10.0)
    assert report["capability_seed"] == 67501
    assert report["capability_seed_source"] == "env"
    assert report["network_seed"] == 67502
    assert report["network_seed_source"] == "env"
    monkeypatch.delenv("COSLIGHT_V2X_CAPABILITY_SEED")
    monkeypatch.delenv("COSLIGHT_V2X_NETWORK_SEED")
    report = audit.build_audit(tmp_path, ttl=10.0)
    assert report["capability_seed"] is None
    assert report["capability_seed_source"] == "unset"


def test_validation_rejects_bad_probe_log(tmp_path):
    data = _probe_data()
    del data["message_age"]
    np.savez_compressed(tmp_path / "probe_log_66501.npz", **data)
    with pytest.raises(ValueError, match="missing keys"):
        audit.build_audit(tmp_path, ttl=10.0)

    bad = _probe_data()
    bad["candidate_mask"][0, 0, 0] = True  # self diagonal
    np.savez_compressed(tmp_path / "probe_log_66501.npz", **bad)
    with pytest.raises(ValueError, match="self diagonal"):
        audit.build_audit(tmp_path, ttl=10.0)
