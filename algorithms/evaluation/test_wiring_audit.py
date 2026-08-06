"""Tests for the static wiring audit (Task 0 / P0-2 gate)."""

from pathlib import Path

from algorithms.evaluation.wiring_audit import (
    METHOD_ENTRY_POINTS,
    audit_method,
    audit_wiring,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_ROW_FIELDS = (
    "method",
    "entry_point",
    "observer_wired",
    "collector_wired",
    "official_metrics_wired",
    "observer_interval_s",
    "interval_source",
    "end_frame_capable",
    "status",
    "missing",
)


def test_audit_covers_all_six_methods():
    result = audit_wiring(REPO_ROOT)
    assert set(result["methods"]) == set(METHOD_ENTRY_POINTS)
    assert set(result["summary"]["ok"]) | set(result["summary"]["needs_fix"]) == (
        set(METHOD_ENTRY_POINTS)
    )


def test_each_row_has_required_fields():
    for method, row in audit_wiring(REPO_ROOT)["methods"].items():
        for key in REQUIRED_ROW_FIELDS:
            assert key in row, f"{method} missing field {key}"
        assert row["method"] == method


def test_maxpressure_fixed_and_senior_fully_wired_at_1s():
    for method in ("fixed", "senior"):
        row = audit_method(REPO_ROOT, method)
        assert row["observer_wired"] is True
        assert row["collector_wired"] is True
        assert row["official_metrics_wired"] is True
        assert row["observer_interval_s"] == 1.0
        assert row["end_frame_capable"] is True
        assert row["status"] == "ok"
        assert row["missing"] == []


def test_ippo_wired_but_observer_interval_needs_fix():
    row = audit_method(REPO_ROOT, "ippo_v8_ep160")
    assert row["observer_wired"] is True
    assert row["collector_wired"] is True
    assert row["official_metrics_wired"] is True
    # M0 gate: all methods must observe at 1.0 s (currently 0.2 s -> fix).
    assert row["observer_interval_s"] != 1.0
    assert row["status"] == "needs_fix"
    assert "observer_interval_1s" in row["missing"]


def test_mappo_fully_wired_at_1s():
    row = audit_method(REPO_ROOT, "mappo_cooperative_ep160")
    assert row["observer_wired"] is True
    assert row["collector_wired"] is True
    assert row["official_metrics_wired"] is True
    assert row["observer_interval_s"] == 1.0
    assert row["end_frame_capable"] is True
    assert row["status"] == "ok"


def test_coslight_vrc_not_yet_wired_needs_fix():
    for method in ("vrc_full", "vrc_nocollab"):
        row = audit_method(REPO_ROOT, method)
        assert row["observer_wired"] is False
        assert row["collector_wired"] is False
        assert row["official_metrics_wired"] is False
        assert row["end_frame_capable"] is False
        assert row["status"] == "needs_fix"
        assert {"observer", "collector", "official_metrics"} <= set(
            row["missing"]
        )
