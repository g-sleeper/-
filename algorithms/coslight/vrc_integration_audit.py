"""CoSLight VRC scheme-3 M0 alignment integration audit (plan Task 3.2).

Pure offline tool (no SUMO / training / final seeds 77501-77510).  Reads the
Step A/B artifacts that the scheme-3 plan produces under
``algorithms/coslight/runs/vrc/`` and emits ``integration_audit.json`` with
the eight M0 alignment facts needed by the preregistration manifest:

  1. ai_frame_interval_seconds effective value == 1.0 (evaluate/train config)
  2. step_length effective value == 0.1 (VRC command)
  3. publish phase / first-message timestamps (from timing_audit.json)
  4. capability hash string sha256(f"{capability_seed}|capability|{vehicle_id}")
     (namespace matches algorithms.v2x.entities.resolve_v2x_enabled /
      algorithms.v2x.messages.stable_hash01)
  5. V2X config hash sha256(canonical JSON of V2XConfig.to_dict())
  6. delivered_at / TTL behavior (Task 2.1 unit tests + timing_audit fields)
  7. pressure_prior_scale / K / checkpoint hash (step_b_freeze.json)
  8. structural gate results for the six gates + Step A/B report paths

Every item is rendered as ``{key, expected, actual, status, note}`` where
``status`` is ``pass`` | ``fail`` | ``pending``.  Missing inputs (Step B not
yet produced, no communication seeds given, ...) degrade to ``pending``
instead of raising, so the script can be unit-tested now and rerun at M0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.v2x.config import V2XConfig  # noqa: E402
from algorithms.v2x.messages import stable_hash01  # noqa: E402

# ---------------------------------------------------------------------------
# Frozen constants (plan Task 2.1 / preregistration 1.1)
# ---------------------------------------------------------------------------

AI_FRAME_INTERVAL_SECONDS_EXPECTED = 1.0
STEP_LENGTH_EXPECTED = 0.1
DEFAULT_VEHICLE_ID = "veh_1"

# Plan Task 2.1 / preregistration 1.1 frozen real-mode V2X config.  The two
# communication seeds (capability/network) are always explicit
# (traffic_seed + 1_000_000) so they stay mandatory CLI/record inputs.
FROZEN_REAL_V2X: Mapping[str, Any] = {
    "penetration_rate": 0.6,
    "default_latency_ms": 100.0,
    "latency_jitter_ms": 50.0,
    "drop_rate": 0.05,
    "bsm_interval_s": 5.0,
    "intent_interval_s": 5.0,
    "spat_interval_s": 5.0,
    "rsm_interval_s": 5.0,
}

_V2X_TO_DICT_KEYS = frozenset(V2XConfig().to_dict().keys())

# The six structural gates (spec §5); kept in sync with vrc_gate_report.py
# (lazily re-imported when torch is available).
GATE_NAMES = (
    "argmax_flip",
    "illegal_action_rate",
    "selection_nonlocal",
    "selection_self",
    "probe_topk_churn",
    "mean_kl",
)

# Task 2.1 / Task 0.1 unit tests that pin the delivered_at / TTL semantics.
TTL_REFERENCE_TESTS = (
    (
        "algorithms/v2x/tests/test_hub.py",
        "test_delivered_at_is_written_into_message_on_delivery",
    ),
    (
        "algorithms/v2x/tests/test_coslight_learned.py",
        "test_cold_start_empty_candidate",
    ),
    (
        "algorithms/v2x/tests/test_coslight_learned.py",
        "test_ttl_hard_filter_and_soft_age_feature",
    ),
    (
        "algorithms/v2x/tests/test_coslight_learned.py",
        "test_real_mode_frozen_config_partial_penetration",
    ),
)

ITEM_KEYS = {
    1: "ai_frame_interval_seconds",
    2: "step_length",
    3: "first_publish_time",
    4: "capability_hash",
    5: "v2x_config_hash",
    6: "delivered_at_ttl",
    7: "freeze_record",
    8: "structural_gates",
}


def _run_path(*parts: str) -> Path:
    return Path(__file__).with_name("runs").joinpath(*parts)


DEFAULT_OUTPUT = _run_path("vrc", "step_b", "integration_audit.json")
DEFAULT_TRAIN_CONFIG = _run_path("vrc", "step_b", "training_manifest.json")
DEFAULT_TIMING_AUDIT = _run_path("vrc", "step_b", "timing_audit.json")
DEFAULT_FREEZE_RECORD = _run_path("vrc", "step_b", "step_b_freeze.json")
DEFAULT_GATE_STEP_A = _run_path("vrc", "step_a", "gate_report.json")
DEFAULT_GATE_STEP_B = _run_path("vrc", "step_b", "gate_report.json")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _entry(key: str, expected: Any, actual: Any, status: str, note: str) -> dict:
    return {
        "key": key,
        "expected": expected,
        "actual": actual,
        "status": status,
        "note": note,
    }


def _load_json(path: Optional[Path]) -> tuple[Optional[Mapping], Optional[str]]:
    """Return (data, error).  Missing file -> (None, None); bad JSON -> (None, msg)."""
    if path is None:
        return None, None
    p = Path(path)
    if not p.is_file():
        return None, None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"unreadable {p}: {exc}"
    if not isinstance(data, Mapping):
        return None, f"{p} is not a JSON object"
    return data, None


def _first_key(data: Mapping, names: Sequence[str]) -> Any:
    for name in names:
        if name in data:
            return data[name]
    return None


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_seed(value: Any) -> Optional[int]:
    """Seeds must be integral ints (V2XConfig validates int)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _compact(value: Any, max_items: int = 5) -> Any:
    """Bound arbitrarily large timing values for a readable JSON report."""
    if isinstance(value, Mapping):
        return {k: _compact(v, max_items) for k, v in list(value.items())[:max_items]}
    if isinstance(value, (list, tuple)):
        head = [_compact(v, max_items) for v in list(value)[:max_items]]
        if len(value) > max_items:
            return {"count": len(value), "head": head}
        return head
    return value


def _scan_keys(
    data: Any,
    keywords: Sequence[str],
    max_depth: int = 6,
) -> list[tuple[str, Any]]:
    """Collect ``root.<path>`` keys whose lowercased name contains a keyword."""
    hits: list[tuple[str, Any]] = []

    def walk(node: Any, prefix: str, depth: int) -> None:
        if depth > max_depth or not isinstance(node, Mapping):
            return
        for key, value in node.items():
            low = str(key).lower()
            if any(kw in low for kw in keywords):
                hits.append((f"{prefix}.{key}", value))
            if isinstance(value, Mapping):
                walk(value, f"{prefix}.{key}", depth + 1)
            elif isinstance(value, list):
                for idx, item in enumerate(list(value)[:50]):
                    if isinstance(item, Mapping):
                        walk(item, f"{prefix}.{key}[{idx}]", depth + 1)

    walk(data, "root", 0)
    return hits


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_file(path: Path) -> Optional[str]:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _gate_names() -> tuple[str, ...]:
    try:
        from algorithms.coslight.vrc_gate_report import GATE_NAMES as names  # type: ignore
        return tuple(names)
    except Exception:  # pragma: no cover - fallback when torch unavailable
        return GATE_NAMES


# ---------------------------------------------------------------------------
# Item builders (each returns the {key, expected, actual, status, note} dict)
# ---------------------------------------------------------------------------


def _audit_ai_frame_interval(
    train_config: Optional[Mapping],
    cli_value: Optional[float],
    src: Optional[Path],
) -> dict:
    key = ITEM_KEYS[1]
    expected = AI_FRAME_INTERVAL_SECONDS_EXPECTED
    actual: Optional[float] = None
    source = None
    if isinstance(train_config, Mapping):
        raw = _first_key(
            train_config,
            ("ai_frame_interval_seconds", "ai_frame_interval", "ai_frame_interval_s"),
        )
        if raw is None and isinstance(train_config.get("simulation_config"), Mapping):
            raw = _first_key(
                train_config["simulation_config"],
                ("ai_frame_interval_seconds", "ai_frame_interval", "ai_frame_interval_s"),
            )
        if raw is not None:
            actual = _as_float(raw)
            source = f"train_config['ai_frame_interval*'] ({src})"
    if actual is None and cli_value is not None:
        actual = cli_value
        source = "CLI --ai-frame-interval"
    if actual is None:
        return _entry(
            key,
            expected,
            None,
            "pending",
            "no train_config/CLI value for ai_frame_interval_seconds "
            "(Step B training_manifest.json not produced yet)",
        )
    ok = math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9)
    return _entry(
        key,
        expected,
        actual,
        "pass" if ok else "fail",
        f"effective SimulationConfig key ai_frame_interval_seconds; source: {source}",
    )


def _audit_step_length(
    train_config: Optional[Mapping],
    cli_value: Optional[float],
    src: Optional[Path],
) -> dict:
    key = ITEM_KEYS[2]
    expected = STEP_LENGTH_EXPECTED
    actual: Optional[float] = None
    source = None
    if isinstance(train_config, Mapping):
        raw = _first_key(train_config, ("step_length", "step_length_s"))
        if raw is None and isinstance(train_config.get("simulation_config"), Mapping):
            raw = _first_key(
                train_config["simulation_config"], ("step_length", "step_length_s")
            )
        if raw is not None:
            actual = _as_float(raw)
            source = f"train_config['step_length'] ({src})"
    if actual is None and cli_value is not None:
        actual = cli_value
        source = "CLI --step-length"
    if actual is None:
        return _entry(
            key,
            expected,
            None,
            "pending",
            "no train_config/CLI value for step_length "
            "(Step B training_manifest.json not produced yet)",
        )
    ok = math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9)
    return _entry(
        key,
        expected,
        actual,
        "pass" if ok else "fail",
        f"VRC command requires --step-length 0.1; source: {source}",
    )


def _audit_first_publish(
    timing_audit: Optional[Mapping],
    src: Optional[Path],
) -> dict:
    key = ITEM_KEYS[3]
    expected = (
        "timing_audit.json records publish phase / first-message timestamps "
        "(per-seed first SPaT publish/delivery time)"
    )
    if timing_audit is None:
        return _entry(
            key,
            expected,
            None,
            "pending",
            f"{src} not found (Task 2.4 timing audit not produced yet)",
        )
    hits = _scan_keys(
        timing_audit, ("publish", "first_message", "first_spat", "cold_start")
    )
    if not hits:
        return _entry(
            key,
            expected,
            None,
            "fail",
            f"{src} exists but no publish/first-message fields found "
            "(expected keys like first_publish_times / first_spat_publish_time / "
            "cold_start_duration_s)",
        )
    actual = {path: _compact(value) for path, value in hits}
    return _entry(
        key,
        expected,
        actual,
        "pass",
        f"fields found in {src}: {', '.join(path for path, _ in hits)}",
    )


def capability_hash(capability_seed: int, vehicle_id: str) -> dict:
    """sha256 hash string + stable_hash01 score for one vehicle.

    Namespace is frozen by plan Task 0.2 / preregistration 1.1:
    ``f"{capability_seed}|capability|{vehicle_id}"`` -- the same string
    ``algorithms.v2x.entities.resolve_v2x_enabled`` hashes with
    ``stable_hash01`` (first 8 bytes of the sha256 digest as a [0,1) score).
    """
    formula = f"{capability_seed}|capability|{vehicle_id}"
    digest = hashlib.sha256(formula.encode("utf-8")).digest()
    hexdigest = digest.hex()
    score = int.from_bytes(digest[:8], "big") / 2**64
    return {
        "hex": hexdigest,
        "score": score,
        "formula": formula,
        "score_matches_stable_hash01": math.isclose(
            score, stable_hash01(formula), rel_tol=0.0, abs_tol=1e-15
        ),
    }


def _audit_capability_hash(
    capability_seed: Optional[int],
    vehicle_id: str,
) -> dict:
    key = ITEM_KEYS[4]
    expected = (
        f"sha256(f'{{capability_seed}}|capability|{vehicle_id}') hexdigest; "
        "namespace matches resolve_v2x_enabled"
    )
    if capability_seed is None:
        return _entry(
            key,
            expected,
            None,
            "pending",
            "no capability_seed (pass --capability-seed or record it in "
            "training_manifest/step_b_freeze/timing_audit v2x_config)",
        )
    result = capability_hash(capability_seed, vehicle_id)
    ok = bool(result["score_matches_stable_hash01"])
    return _entry(
        key,
        expected,
        {"hash": f"sha256:{result['hex']}", "formula": result["formula"]},
        "pass" if ok else "fail",
        (
            f"stable_hash01 score {result['score']:.17g} == "
            f"resolve_v2x_enabled namespace: {result['score_matches_stable_hash01']}"
        ),
    )


def v2x_config_hash(
    capability_seed: int,
    network_seed: int,
    **overrides: Any,
) -> dict:
    """sha256 of the canonical JSON serialization of V2XConfig.to_dict()."""
    params = dict(FROZEN_REAL_V2X)
    params.update({k: v for k, v in overrides.items() if k in _V2X_TO_DICT_KEYS})
    params["capability_seed"] = capability_seed
    params["network_seed"] = network_seed
    if isinstance(params.get("connected_classes"), list):
        params["connected_classes"] = frozenset(params["connected_classes"])
    config = V2XConfig(**params)
    to_dict = config.to_dict()
    canonical = _canonical_json(to_dict)
    return {
        "hex": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "canonical_json": canonical,
        "config": to_dict,
    }


def _audit_v2x_config_hash(
    capability_seed: Optional[int],
    network_seed: Optional[int],
    v2x_params: Mapping[str, Any],
) -> dict:
    key = ITEM_KEYS[5]
    expected = (
        "sha256(V2XConfig.to_dict() canonical JSON) "
        "(penetration/latency/drop/seed/interval and all remaining fields)"
    )
    if capability_seed is None or network_seed is None:
        return _entry(
            key,
            expected,
            None,
            "pending",
            "capability_seed/network_seed missing (Step B communication seeds "
            "not recorded / not passed)",
        )
    overrides = {
        k: v for k, v in v2x_params.items()
        if k not in ("capability_seed", "network_seed")
    }
    result = v2x_config_hash(capability_seed, network_seed, **overrides)
    return _entry(
        key,
        expected,
        {"hash": f"sha256:{result['hex']}", "config": result["config"]},
        "pass",
        (
            "canonical serialization: json.dumps(V2XConfig.to_dict(), "
            "sort_keys=True, separators=(',', ':'))"
        ),
    )


def _audit_delivered_at_ttl(
    timing_audit: Optional[Mapping],
    src: Optional[Path],
) -> dict:
    key = ITEM_KEYS[6]
    expected = (
        "delivered_at stamped at hub delivery + TTL hard filter (age < TTL) + "
        "cold-start empty candidate (Task 2.1 unit tests + timing_audit.json)"
    )
    refs = []
    missing_refs = []
    for rel_path, test_name in TTL_REFERENCE_TESTS:
        test_file = REPO_ROOT / rel_path
        found = test_file.is_file() and test_name in test_file.read_text(
            encoding="utf-8", errors="ignore"
        )
        refs.append({"file": rel_path, "test": test_name, "found": found})
        if not found:
            missing_refs.append(f"{rel_path}::{test_name}")
    if timing_audit is None:
        return _entry(
            key,
            expected,
            None,
            "pending",
            f"{src} not found; Task 2.1 reference tests present: "
            f"{sum(1 for r in refs if r['found'])}/{len(refs)}",
        )
    if missing_refs:
        return _entry(
            key,
            expected,
            {"reference_tests": refs},
            "fail",
            f"Task 2.1 reference tests missing: {missing_refs}",
        )
    hits = _scan_keys(timing_audit, ("delivered_at", "ttl", "age", "delay"))
    if not hits:
        return _entry(
            key,
            expected,
            {"reference_tests": refs},
            "fail",
            f"{src} exists but no delivered_at/ttl/age/delay fields found",
        )
    actual = {
        "reference_tests": [
            f"{r['file']}::{r['test']}" for r in refs if r["found"]
        ],
        "timing_fields": {path: _compact(value) for path, value in hits},
    }
    return _entry(
        key,
        expected,
        actual,
        "pass",
        (
            f"Task 2.1 unit tests present ({len(refs)}/{len(refs)}) and "
            f"{src} records delivered_at/ttl/age/delay fields"
        ),
    )


def _audit_freeze_record(
    freeze: Optional[Mapping],
    checkpoint_cli: Optional[Path],
    src: Optional[Path],
) -> dict:
    key = ITEM_KEYS[7]
    expected = (
        "pressure_prior_scale / K / checkpoint hash frozen in step_b_freeze.json"
    )
    if freeze is None:
        return _entry(
            key,
            expected,
            None,
            "pending",
            f"{src} not found (Task 2.5 freeze record not produced yet)",
        )
    scale = _first_key(freeze, ("pressure_prior_scale", "alpha_selected", "alpha"))
    top_k = _first_key(freeze, ("top_k", "K", "k"))
    stored_hash = _first_key(freeze, ("checkpoint_hash", "checkpoint_sha256"))
    ckpt_ref = _first_key(freeze, ("checkpoint_path", "checkpoint"))
    hash_path = Path(checkpoint_cli) if checkpoint_cli is not None else None
    if hash_path is None and ckpt_ref is not None:
        hash_path = Path(ckpt_ref)
    computed_hash = None
    hash_source = None
    if hash_path is not None:
        computed_hash = _sha256_file(hash_path)
        if computed_hash is not None:
            hash_source = f"file sha256 ({hash_path})"
    checkpoint_hash = stored_hash if stored_hash is not None else computed_hash
    missing = []
    if scale is None:
        missing.append("pressure_prior_scale/alpha_selected")
    if top_k is None:
        missing.append("K/top_k")
    if checkpoint_hash is None:
        missing.append("checkpoint_hash (no freeze record and no readable --checkpoint)")

    mismatch = bool(
        stored_hash is not None
        and computed_hash is not None
        and stored_hash != computed_hash
    )
    actual = {
        "pressure_prior_scale": scale,
        "top_k": top_k,
        "checkpoint_hash": checkpoint_hash,
        "checkpoint_hash_source": (
            "freeze_record" if stored_hash is not None else hash_source
        ),
    }
    note = f"source: {src}"
    if mismatch:
        note += (
            f"; MISMATCH: freeze checkpoint_hash {stored_hash} != "
            f"file sha256 {computed_hash}"
        )
    if missing:
        note += f"; missing: {', '.join(missing)}"
    status = "fail" if mismatch else ("pending" if missing else "pass")
    return _entry(key, expected, actual, status, note)


def _audit_gates(
    gate_a: Optional[Mapping],
    gate_b: Optional[Mapping],
    src_a: Optional[Path],
    src_b: Optional[Path],
) -> dict:
    key = ITEM_KEYS[8]
    expected = (
        "six structural gates (spec §5) PASS in Step A and Step B gate reports "
        "+ report paths"
    )
    names = _gate_names()

    def _extract(report: Optional[Mapping], src: Optional[Path]) -> dict:
        if report is None:
            return {"path": str(src) if src else None, "present": False, "gates": None}
        gates = report.get("gates")
        entries = {}
        if isinstance(gates, Mapping):
            for name in names:
                item = gates.get(name)
                if isinstance(item, Mapping) and "pass" in item:
                    entries[name] = {
                        "value": item.get("value"),
                        "pass": bool(item.get("pass")),
                    }
                else:
                    entries[name] = None
        return {
            "path": str(src),
            "present": True,
            "gates": entries,
            "step_a_pass": report.get("step_a_pass"),
        }

    a = _extract(gate_a, src_a)
    b = _extract(gate_b, src_b)
    if not a["present"] and not b["present"]:
        return _entry(
            key,
            expected,
            {"step_a": a, "step_b": b},
            "pending",
            "neither Step A nor Step B gate_report.json found "
            "(Task 1.3 / Task 2.4 not produced yet)",
        )
    if a["present"] and not a["gates"]:
        return _entry(
            key,
            expected,
            {"step_a": a, "step_b": b},
            "fail",
            f"Step A report {a['path']} has no/partial 'gates' mapping",
        )
    if b["present"] and not b["gates"]:
        return _entry(
            key,
            expected,
            {"step_a": a, "step_b": b},
            "fail",
            f"Step B report {b['path']} has no/partial 'gates' mapping",
        )
    if not b["present"]:
        return _entry(
            key,
            expected,
            {"step_a": a, "step_b": b},
            "pending",
            f"Step B gate report {src_b} not found yet (Step B pending); "
            f"Step A report present at {a['path']}",
        )
    failed = [
        name
        for name in names
        if (a["gates"].get(name) or {}).get("pass") is not True
        or (b["gates"].get(name) or {}).get("pass") is not True
    ]
    actual = {
        "step_a": {"path": a["path"], "gates": a["gates"], "step_a_pass": a["step_a_pass"]},
        "step_b": {"path": b["path"], "gates": b["gates"], "step_a_pass": b["step_a_pass"]},
    }
    status = "fail" if failed else "pass"
    note = (
        f"reports: Step A {a['path']}, Step B {b['path']}"
        + (f"; FAILED gates: {failed}" if failed else "; all six gates PASS")
    )
    return _entry(key, expected, actual, status, note)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def build_audit(
    *,
    train_config_path: Optional[str | Path] = None,
    gate_report_step_a: Optional[str | Path] = None,
    gate_report_step_b: Optional[str | Path] = None,
    timing_audit_path: Optional[str | Path] = None,
    freeze_record_path: Optional[str | Path] = None,
    checkpoint_path: Optional[str | Path] = None,
    capability_seed: Optional[int] = None,
    network_seed: Optional[int] = None,
    vehicle_id: str = DEFAULT_VEHICLE_ID,
    ai_frame_interval: Optional[float] = None,
    step_length: Optional[float] = None,
    v2x_penetration: Optional[float] = None,
    v2x_default_latency_ms: Optional[float] = None,
    v2x_latency_jitter_ms: Optional[float] = None,
    v2x_drop_rate: Optional[float] = None,
    v2x_interval_s: Optional[float] = None,
) -> dict:
    """Assemble the eight audit items; missing inputs degrade to pending."""

    def _source(name: str, path: Optional[Path], data: Optional[Mapping]) -> dict:
        p = Path(path) if path is not None else None
        return {
            "name": name,
            "path": str(p) if p is not None else None,
            "exists": p is not None and p.is_file(),
            "readable": data is not None,
        }

    train_config, _train_err = _load_json(train_config_path)
    timing_audit, _timing_err = _load_json(timing_audit_path)
    freeze, _freeze_err = _load_json(freeze_record_path)
    gate_a, _a_err = _load_json(gate_report_step_a)
    gate_b, _b_err = _load_json(gate_report_step_b)

    # Resolve V2X params: frozen real config <- train_config v2x_config <-
    # freeze v2x_config <- CLI overrides (seeds handled separately).
    v2x_params: dict[str, Any] = dict(FROZEN_REAL_V2X)
    for record in (train_config, freeze):
        if isinstance(record, Mapping) and isinstance(record.get("v2x_config"), Mapping):
            for k, v in record["v2x_config"].items():
                if k in _V2X_TO_DICT_KEYS:
                    v2x_params[k] = v
    cli_v2x = {
        "penetration_rate": v2x_penetration,
        "default_latency_ms": v2x_default_latency_ms,
        "latency_jitter_ms": v2x_latency_jitter_ms,
        "drop_rate": v2x_drop_rate,
        "spat_interval_s": v2x_interval_s,
    }
    for k, v in cli_v2x.items():
        if v is not None:
            v2x_params[k] = v
    if capability_seed is not None:
        v2x_params["capability_seed"] = capability_seed
    if network_seed is not None:
        v2x_params["network_seed"] = network_seed
    resolved_cap_seed = _as_seed(v2x_params.get("capability_seed"))
    resolved_net_seed = _as_seed(v2x_params.get("network_seed"))

    items = [
        _audit_ai_frame_interval(train_config, ai_frame_interval, train_config_path),
        _audit_step_length(train_config, step_length, train_config_path),
        _audit_first_publish(timing_audit, timing_audit_path),
        _audit_capability_hash(resolved_cap_seed, vehicle_id),
        _audit_v2x_config_hash(resolved_cap_seed, resolved_net_seed, v2x_params),
        _audit_delivered_at_ttl(timing_audit, timing_audit_path),
        _audit_freeze_record(freeze, checkpoint_path, freeze_record_path),
        _audit_gates(gate_a, gate_b, gate_report_step_a, gate_report_step_b),
    ]

    counts = {"pass": 0, "pending": 0, "fail": 0}
    for item in items:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    overall = (
        "fail" if counts["fail"] else ("pending" if counts["pending"] else "pass")
    )

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "items": items,
        "summary": {**counts, "overall": overall},
        "input_sources": [
            _source("train_config", train_config_path, train_config),
            _source("timing_audit", timing_audit_path, timing_audit),
            _source("freeze_record", freeze_record_path, freeze),
            _source("gate_report_step_a", gate_report_step_a, gate_a),
            _source("gate_report_step_b", gate_report_step_b, gate_b),
        ],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "CoSLight VRC scheme-3 M0 integration audit: collect/verify the "
            "eight preregistration manifest prerequisites and write "
            "integration_audit.json (plan Task 3.2)."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"output JSON (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--train-config",
        type=Path,
        default=DEFAULT_TRAIN_CONFIG,
        help=f"training_manifest/training_config JSON (default: {DEFAULT_TRAIN_CONFIG})",
    )
    parser.add_argument(
        "--gate-report-step-a",
        type=Path,
        default=DEFAULT_GATE_STEP_A,
        help=f"Step A gate report (default: {DEFAULT_GATE_STEP_A})",
    )
    parser.add_argument(
        "--gate-report-step-b",
        type=Path,
        default=DEFAULT_GATE_STEP_B,
        help=f"Step B gate report (default: {DEFAULT_GATE_STEP_B})",
    )
    parser.add_argument(
        "--timing-audit",
        type=Path,
        default=DEFAULT_TIMING_AUDIT,
        help=f"Task 2.4 timing audit (default: {DEFAULT_TIMING_AUDIT})",
    )
    parser.add_argument(
        "--freeze-record",
        type=Path,
        default=DEFAULT_FREEZE_RECORD,
        help=f"Task 2.5 freeze record (default: {DEFAULT_FREEZE_RECORD})",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Step B checkpoint file to hash when the freeze record lacks a hash",
    )
    parser.add_argument("--capability-seed", type=int, default=None)
    parser.add_argument("--network-seed", type=int, default=None)
    parser.add_argument("--vehicle-id", default=DEFAULT_VEHICLE_ID)
    parser.add_argument("--ai-frame-interval", type=float, default=None)
    parser.add_argument("--step-length", type=float, default=None)
    parser.add_argument("--v2x-penetration", type=float, default=None)
    parser.add_argument("--v2x-default-latency-ms", type=float, default=None)
    parser.add_argument("--v2x-latency-jitter-ms", type=float, default=None)
    parser.add_argument("--v2x-drop-rate", type=float, default=None)
    parser.add_argument("--v2x-interval-s", type=float, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = build_audit(
        train_config_path=args.train_config,
        gate_report_step_a=args.gate_report_step_a,
        gate_report_step_b=args.gate_report_step_b,
        timing_audit_path=args.timing_audit,
        freeze_record_path=args.freeze_record,
        checkpoint_path=args.checkpoint,
        capability_seed=args.capability_seed,
        network_seed=args.network_seed,
        vehicle_id=args.vehicle_id,
        ai_frame_interval=args.ai_frame_interval,
        step_length=args.step_length,
        v2x_penetration=args.v2x_penetration,
        v2x_default_latency_ms=args.v2x_default_latency_ms,
        v2x_latency_jitter_ms=args.v2x_latency_jitter_ms,
        v2x_drop_rate=args.v2x_drop_rate,
        v2x_interval_s=args.v2x_interval_s,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "summary": report["summary"],
                "items": [
                    {"key": item["key"], "status": item["status"]}
                    for item in report["items"]
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 1 if report["summary"]["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
