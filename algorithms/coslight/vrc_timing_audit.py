"""Step B timing / candidate audit for CoSLight VRC (plan Task 2.4 Step 2).

Standalone, model-free, numpy-only offline tool: reads Task 1.2 probe npz
logs (``probe_log_<seed>.npz``) and reports per-seed timing and candidate-set
statistics plus the Step B structural-gate assertion:

  * decision moments (``simulation_time``) and per-decision |C_i(t)| stats
    (expected: first decision empty, later decisions ~ (agents-1)*(1-drop));
  * first SPaT publish / delivery moment (cold start);
  * age_norm / delay_norm statistics (mean, quantiles);
  * assertion |C_i(t)| > 0 over > 50% of valid decision rows, otherwise the
    structural gate is considered FAILED (spec / plan Task 2.4 Step 2);
  * publish phase (first message moment) plus capability_seed / network_seed
    derived from CLI or COSLIGHT_V2X_* env, written to the output JSON for the
    pre-registration 4.6 manifest record.

Frozen probe-log schema (Task 1.2, shared with vrc_gate_report.py):
    simulation_time   [T]
    observations      [T, a, OBS_DIM]
    valid_counts      [T, a]
    action_masks      [T, a, na] bool
    phase_features    [T, a, na, PHASE_FEATURES]
    candidate_mask    [T, a, a] bool
    message_features  [T, a, a, MSG_FEATURE_DIM]
    message_age       [T, a, a]          (age_norm, clamped [0, 1])
    message_delay     [T, a, a]          (delay_norm, clamped [0, 1])
    actions           [T, a]

Delivery / publish inference (per plan Task 2.4 Step 2, TTL frozen 10.0 s):
    delivered_at = sim_time - age_norm * TTL
    publish_at   = delivered_at - delay_norm * TTL

Caveat (recorded in the report): age/delay only describe the *most recently
delivered* valid SPaT per source and are clamped to [0, 1], so the derived
times are exact only when the first evidence for a source is fresh
(age_norm < 1, delay_norm < 1); otherwise they are bounds:
    age_norm == 1  -> delivered_at <= sim_time - TTL
    delay_norm == 1 -> publish_at >= delivered_at - TTL
``first_seen_at`` (earliest decision moment with any delivery evidence) is
always a safe upper bound for the true first-delivery time.  In ideal mode
(age/delay identically 0) the derived times degenerate to the decision
moment itself; the formal real audit runs on Step B probe logs after
training.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Frozen Task 1.2 probe-log keys (shared with vrc_gate_report.PROBE_KEYS).
PROBE_KEYS = frozenset(
    {
        "simulation_time",
        "observations",
        "valid_counts",
        "action_masks",
        "phase_features",
        "candidate_mask",
        "message_features",
        "message_age",
        "message_delay",
        "actions",
    }
)

TTL_ENV = "COSLIGHT_VRC_TTL"
TTL_DEFAULT = 10.0
CAPABILITY_SEED_ENV = "COSLIGHT_V2X_CAPABILITY_SEED"
NETWORK_SEED_ENV = "COSLIGHT_V2X_NETWORK_SEED"

# Quantiles reported for age_norm / delay_norm (fraction labels).
QUANTILE_LABELS = ("0", "0.25", "0.5", "0.75", "0.9", "0.99", "1")
QUANTILES = tuple(float(label) for label in QUANTILE_LABELS)

# Pre-registration 4.6 manifest record fields that this audit feeds.
MANIFEST_FIELDS = ("publish_phase", "capability_seed", "network_seed")


def _r(value: float, ndigits: int = 6) -> float:
    """Round a float for stable JSON output (np scalar -> python float)."""
    return round(float(value), ndigits)


def _fmean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def _env_seed(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or raw == "" or raw == "None":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _resolve_ttl(cli_value: Optional[float]) -> Tuple[float, str]:
    if cli_value is not None:
        return float(cli_value), "cli"
    raw = os.environ.get(TTL_ENV)
    if raw is not None and raw != "" and raw != "None":
        try:
            return float(raw), "env"
        except (TypeError, ValueError):
            pass
    return TTL_DEFAULT, "default"


def discover_probe_logs(directory: str | Path) -> List[Tuple[str, Path]]:
    """Return sorted (seed, path) pairs for ``probe_log_<seed>.npz`` files."""
    entries: List[Tuple[str, Path]] = []
    for path in sorted(Path(directory).glob("probe_log_*.npz")):
        entries.append((path.stem[len("probe_log_"):], path))
    return entries


def load_probe_npz(path: str | Path) -> dict:
    """Load one Task 1.2 probe npz into a plain dict of numpy arrays."""
    with np.load(path) as data:
        return {key: np.array(data[key]) for key in data.files}


def validate_probe_data(data: Mapping[str, np.ndarray], label: str) -> None:
    """Lightweight schema/shape validation for the timing audit.

    Unlike vrc_gate_report (which validates against a model), this tool only
    checks the keys and the shapes it actually consumes; the remaining frozen
    keys are required so a Task 1.2 probe npz is never misread.
    """
    missing = PROBE_KEYS - set(data)
    if missing:
        raise ValueError(f"{label} is missing keys: {sorted(missing)}")
    sim_time = np.asarray(data["simulation_time"])
    if sim_time.ndim != 1 or sim_time.shape[0] == 0:
        raise ValueError(f"{label} simulation_time must be 1-D and non-empty")
    if not np.all(np.isfinite(sim_time)):
        raise ValueError(f"{label} simulation_time must be finite")
    if np.any(np.diff(sim_time) < 0):
        raise ValueError(f"{label} simulation_time must be non-decreasing")
    time_steps = int(sim_time.shape[0])
    for key in ("candidate_mask", "message_age", "message_delay"):
        arr = np.asarray(data[key])
        if arr.ndim != 3 or arr.shape[0] != time_steps or arr.shape[1] != arr.shape[2]:
            raise ValueError(
                f"{label} {key} shape mismatch: expected "
                f"[T={time_steps}, a, a], got {tuple(arr.shape)}"
            )
    agents = int(np.asarray(data["candidate_mask"]).shape[1])
    for key in ("valid_counts", "actions"):
        arr = np.asarray(data[key])
        if arr.shape != (time_steps, agents):
            raise ValueError(
                f"{label} {key} shape mismatch: expected {(time_steps, agents)}, "
                f"got {tuple(arr.shape)}"
            )
    diagonal = np.eye(agents, dtype=bool)
    if bool((np.asarray(data["candidate_mask"], dtype=bool) & diagonal).any()):
        raise ValueError(
            f"{label} candidate_mask includes the self diagonal "
            "(frozen VRC semantics: i not in C_i(t))"
        )


def _evidence_masks(data: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Return evidence / fresh / stale masks over [T, a, a] entries.

    * evidence: a valid SPaT from source j has been delivered to receiver i
      (candidate, or age/delay non-zero from a delivered-but-stale message);
    * fresh: the entry is in the candidate set (age_norm < 1);
    * stale: delivered but age_norm clamped to 1.0 (not a candidate).
    """
    candidate = np.asarray(data["candidate_mask"], dtype=bool)
    age = np.asarray(data["message_age"], dtype=np.float64)
    delay = np.asarray(data["message_delay"], dtype=np.float64)
    evidence = candidate | (age > 0.0) | (delay > 0.0)
    fresh = candidate
    stale = evidence & (age >= 1.0)
    return {
        "evidence": evidence,
        "fresh": fresh,
        "stale": stale,
        "age": age,
        "delay": delay,
    }


def _distribution_stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "quantiles": {label: None for label in QUANTILE_LABELS},
        }
    return {
        "count": int(values.size),
        "mean": _r(_fmean(values)),
        "quantiles": {
            label: _r(np.quantile(values, q))
            for label, q in zip(QUANTILE_LABELS, QUANTILES)
        },
    }


def audit_seed(
    data: Mapping[str, np.ndarray],
    *,
    ttl: float,
    seed: Optional[str] = None,
    probe_path: Optional[str | Path] = None,
) -> dict:
    """Run the timing / candidate audit for one seed's probe log."""
    validate_probe_data(data, f"probe log {seed or ''}".strip())
    sim_time = np.asarray(data["simulation_time"], dtype=np.float64)
    valid = np.asarray(data["valid_counts"]) > 0
    candidate = np.asarray(data["candidate_mask"], dtype=bool)
    masks = _evidence_masks(data)
    evidence = masks["evidence"]
    stale = masks["stale"]
    age = masks["age"]
    delay = masks["delay"]

    time_steps, agents, _ = candidate.shape
    cardinality = candidate.sum(axis=-1)  # [T, a]

    # --- |C_i(t)| distribution ---
    valid_cardinality = np.where(valid, cardinality, -1)
    first_idx = 0
    first_valid = valid[first_idx]
    nonfirst_valid = valid[1:]
    nonfirst_cardinality = valid_cardinality[1:][nonfirst_valid]
    all_cardinality = valid_cardinality[valid]
    first_decision_mean = (
        _r(float(cardinality[first_idx][first_valid].mean()))
        if first_valid.any()
        else 0.0
    )
    nonfirst_stats = (
        {
            "min": _r(float(nonfirst_cardinality.min())),
            "mean": _r(float(nonfirst_cardinality.mean())),
            "max": _r(float(nonfirst_cardinality.max())),
        }
        if nonfirst_cardinality.size
        else {"min": 0.0, "mean": 0.0, "max": 0.0}
    )
    cardinality_by_decision: List[dict] = []
    for t in range(time_steps):
        row_valid = valid[t]
        card = cardinality[t][row_valid]
        nonempty = float((card > 0).mean()) if row_valid.any() else 0.0
        cardinality_by_decision.append(
            {
                "simulation_time": _r(float(sim_time[t])),
                "nonempty_fraction": _r(nonempty),
                "min": _r(float(card.min())) if card.size else 0.0,
                "mean": _r(float(card.mean())) if card.size else 0.0,
                "max": _r(float(card.max())) if card.size else 0.0,
            }
        )

    nonempty_candidate_row_fraction = (
        float((cardinality > 0)[valid].mean()) if valid.any() else 0.0
    )
    nonempty_decisions = [
        t for t in range(time_steps)
        if valid[t].any() and bool((cardinality[t] > 0)[valid[t]].any())
    ]
    nonempty_decision_fraction = (
        len(nonempty_decisions) / time_steps if time_steps else 0.0
    )
    # Plan Task 2.4 Step 2 assertion (strictly > 0.5 of valid decision rows).
    nonempty_pass = bool(nonempty_candidate_row_fraction > 0.5)

    # --- age / delay statistics over delivered-message evidence ---
    age_evidence = age[evidence]
    delay_evidence = delay[evidence]
    age_stats = _distribution_stats(age_evidence)
    delay_stats = _distribution_stats(delay_evidence)
    stale_fraction = (
        _r(float(stale.sum()) / float(evidence.sum())) if evidence.any() else 0.0
    )

    # --- delivery / publish time inference (plan formula) ---
    if evidence.any():
        sim_grid = np.broadcast_to(
            sim_time[:, None, None], (time_steps, agents, agents)
        )
        delivered_at = sim_grid - age * ttl          # exact iff age < 1
        publish_at = delivered_at - delay * ttl      # exact iff age < 1 and delay < 1
        exact_delivered = evidence & (age < 1.0)
        exact_publish = evidence & (age < 1.0) & (delay < 1.0)

        first_seen_at = _r(float(sim_time[np.argwhere(evidence.any(axis=(1, 2)))[0, 0]]))
        min_delivered = float(np.min(delivered_at[evidence]))
        min_publish = float(np.min(publish_at[evidence]))
        first_delivered_exact = bool(exact_delivered[evidence & (delivered_at == min_delivered)].any())
        first_publish_exact = bool(exact_publish[evidence & (publish_at == min_publish)].any())

        per_source: Dict[str, dict] = {}
        for j in range(agents):
            col_evidence = evidence[:, :, j]
            if not col_evidence.any():
                per_source[str(j)] = {
                    "first_seen_at": None,
                    "first_delivered_at": None,
                    "first_delivered_exact": None,
                    "first_publish_at": None,
                    "first_publish_exact": None,
                }
                continue
            seen_t = float(np.min(sim_time[np.argwhere(col_evidence.any(axis=1))[0, 0]]))
            col_delivered = delivered_at[:, :, j][col_evidence]
            col_publish = publish_at[:, :, j][col_evidence]
            col_exact_d = exact_delivered[:, :, j][col_evidence]
            col_exact_p = exact_publish[:, :, j][col_evidence]
            d0 = float(np.min(col_delivered))
            p0 = float(np.min(col_publish))
            per_source[str(j)] = {
                "first_seen_at": _r(seen_t),
                "first_delivered_at": _r(d0),
                "first_delivered_exact": bool(col_exact_d[col_delivered == d0].any()),
                "first_publish_at": _r(p0),
                "first_publish_exact": bool(col_exact_p[col_publish == p0].any()),
            }
    else:
        first_seen_at = None
        min_delivered = None
        min_publish = None
        first_delivered_exact = None
        first_publish_exact = None
        per_source = {}

    if min_delivered is not None:
        cold_start_duration_s = min_delivered
        cold_start_inferred = "exact" if first_delivered_exact else "upper_bound"
    elif first_seen_at is not None:
        cold_start_duration_s = first_seen_at
        cold_start_inferred = "upper_bound"
    else:
        cold_start_duration_s = None
        cold_start_inferred = "none"

    return {
        "seed": seed,
        "probe_log": str(probe_path) if probe_path is not None else None,
        "num_decision_moments": time_steps,
        "first_decision_at": _r(float(sim_time[0])),
        "decision_times": [_r(float(t)) for t in sim_time],
        "candidate_cardinality": {
            "min": _r(float(all_cardinality.min())) if all_cardinality.size else 0.0,
            "mean": _r(float(all_cardinality.mean())) if all_cardinality.size else 0.0,
            "max": _r(float(all_cardinality.max())) if all_cardinality.size else 0.0,
            "first_decision_mean": first_decision_mean,
            "nonfirst_min": nonfirst_stats["min"],
            "nonfirst_mean": nonfirst_stats["mean"],
            "nonfirst_max": nonfirst_stats["max"],
        },
        "cardinality_by_decision": cardinality_by_decision,
        "nonempty_candidate_row_fraction": _r(nonempty_candidate_row_fraction),
        "nonempty_decision_fraction": _r(nonempty_decision_fraction),
        "nonempty_candidate_row_fraction_pass": nonempty_pass,
        "age_norm": age_stats,
        "delay_norm": delay_stats,
        "stale_fraction": stale_fraction,
        "first_seen_at": _r(first_seen_at) if first_seen_at is not None else None,
        "first_delivered_at": _r(min_delivered) if min_delivered is not None else None,
        "first_delivered_exact": first_delivered_exact,
        "first_publish_at": _r(min_publish) if min_publish is not None else None,
        "first_publish_exact": first_publish_exact,
        "cold_start_duration_s": (
            _r(cold_start_duration_s) if cold_start_duration_s is not None else None
        ),
        "cold_start_inferred": cold_start_inferred,
        "per_source_first": per_source,
        "num_evidence_entries": int(evidence.sum()),
        "pass": nonempty_pass,
    }


def build_audit(
    probe_dir: str | Path,
    *,
    ttl: Optional[float] = None,
    capability_seed: Optional[int] = None,
    network_seed: Optional[int] = None,
    seeds: Optional[Sequence[str]] = None,
) -> dict:
    """Run the timing audit over all probe logs in ``probe_dir``.

    ``capability_seed`` / ``network_seed`` fall back to the COSLIGHT_V2X_*
    environment variables when not given (pre-registration 4.6 manifest
    derivation record); ``ttl`` falls back to COSLIGHT_VRC_TTL then 10.0.
    """
    ttl_value, ttl_source = _resolve_ttl(ttl)
    if ttl_value <= 0.0:
        raise ValueError(f"TTL must be > 0, got {ttl_value}")
    discovered = discover_probe_logs(probe_dir)
    if not discovered:
        raise FileNotFoundError(
            f"no probe_log_<seed>.npz files found in {probe_dir}"
        )
    if seeds is not None:
        wanted = set(seeds)
        discovered = [(s, p) for s, p in discovered if s in wanted]
    if not discovered:
        raise FileNotFoundError(f"no requested seeds found in {probe_dir}")

    cap_seed = capability_seed if capability_seed is not None else _env_seed(CAPABILITY_SEED_ENV)
    net_seed = network_seed if network_seed is not None else _env_seed(NETWORK_SEED_ENV)

    per_seed: Dict[str, dict] = {}
    for seed, path in discovered:
        data = load_probe_npz(path)
        per_seed[seed] = audit_seed(
            data, ttl=ttl_value, seed=seed, probe_path=path
        )
    overall_pass = all(entry["pass"] for entry in per_seed.values())
    return {
        "schema": "coslight.vrc.timing_audit.v1",
        "probe_log_dir": str(probe_dir),
        "ttl_s": ttl_value,
        "ttl_source": ttl_source,
        "capability_seed": cap_seed,
        "capability_seed_source": (
            "cli" if capability_seed is not None else
            ("env" if _env_seed(CAPABILITY_SEED_ENV) is not None else "unset")
        ),
        "network_seed": net_seed,
        "network_seed_source": (
            "cli" if network_seed is not None else
            ("env" if _env_seed(NETWORK_SEED_ENV) is not None else "unset")
        ),
        "seeds": list(per_seed.keys()),
        "num_seeds": len(per_seed),
        "per_seed": per_seed,
        "pass": overall_pass,
        "note": (
            "age_norm/delay_norm are clamped to [0,1] and reflect the most "
            "recently delivered valid SPaT per source, so delivered_at/ "
            "publish_at are exact only when the first evidence is fresh "
            "(age_norm<1 and delay_norm<1); otherwise they are bounds "
            "(delivered_at <= sim_time - TTL, publish_at >= delivered_at - "
            "TTL). first_seen_at is a safe upper bound for the true "
            "first-delivery moment. Formal real audit runs on Step B probe "
            "logs after training."
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Step B timing / candidate audit for CoSLight VRC (plan Task 2.4 "
            "Step 2): per-seed decision moments, |C_i(t)| distribution, first "
            "SPaT publish/delivery, age/delay stats and the nonempty-candidate "
            "assertion (> 50% of valid decision rows)."
        )
    )
    parser.add_argument(
        "--probe-log", type=Path, required=True,
        help="directory with one probe_log_<seed>.npz per development seed",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("timing_audit.json"),
        help="output JSON path (default: timing_audit.json)",
    )
    parser.add_argument(
        "--ttl", type=float, default=None,
        help="VRC freshness TTL in seconds (default: $COSLIGHT_VRC_TTL or 10.0)",
    )
    parser.add_argument(
        "--capability-seed", type=int, default=None,
        help="capability seed for the pre-registration 4.6 manifest record "
        "(default: $COSLIGHT_V2X_CAPABILITY_SEED)",
    )
    parser.add_argument(
        "--network-seed", type=int, default=None,
        help="network seed for the pre-registration 4.6 manifest record "
        "(default: $COSLIGHT_V2X_NETWORK_SEED)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = build_audit(
        args.probe_log,
        ttl=args.ttl,
        capability_seed=args.capability_seed,
        network_seed=args.network_seed,
    )
    output = Path(args.output)
    if output.parent != Path("."):
        output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {
        "probe_log_dir": report["probe_log_dir"],
        "ttl_s": report["ttl_s"],
        "ttl_source": report["ttl_source"],
        "capability_seed": report["capability_seed"],
        "network_seed": report["network_seed"],
        "num_seeds": report["num_seeds"],
        "pass": report["pass"],
        "per_seed_summary": {
            seed: {
                "decision_moments": entry["num_decision_moments"],
                "nonempty_candidate_row_fraction": entry["nonempty_candidate_row_fraction"],
                "nonempty_candidate_row_fraction_pass": entry["nonempty_candidate_row_fraction_pass"],
                "first_delivered_at": entry["first_delivered_at"],
                "first_delivered_exact": entry["first_delivered_exact"],
                "first_publish_at": entry["first_publish_at"],
                "first_publish_exact": entry["first_publish_exact"],
                "cold_start_duration_s": entry["cold_start_duration_s"],
                "candidate_cardinality_mean": entry["candidate_cardinality"]["mean"],
                "age_norm_mean": entry["age_norm"]["mean"],
                "delay_norm_mean": entry["delay_norm"]["mean"],
            }
            for seed, entry in report["per_seed"].items()
        },
        "output": str(output),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
