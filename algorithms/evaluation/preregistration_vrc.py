"""VRC pre-registration statistics core (Task D).

Implements the frozen protocol of
docs/superpowers/specs/2026-08-06-vrc-preregistration-design.md:

- main metric M = all_waiting_total_s / departed_count (per-seed and pooled);
- anchor selection on the dev set (pooled lowest, then median, then frozen order);
- paired Wilcoxon / win-rate reusing algorithms.ippo.gate_stats;
- paired seed-cluster bootstrap (b=100_000, seed=20260806) for ratio/RR/RD and
  mean-difference gates; UCB95 = 95% percentile, LCB95 = 5% percentile;
- secondary non-inferiority gates (spec 2.4), safety two-tier gate (2.5),
  end-of-sim zero-anchor absolute gates (2.6);
- Overall intersection-union verdict (PASS / FAIL / INVALID), dev/final seed
  hard protection, and manifest build/validate (Task H).

The audit never recalibrates thresholds: any fuel-audit status other than
``pass`` disables the fuel gate (INVALID) instead of guessing a tolerance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

import numpy as np

from algorithms.evaluation.unified_schema import is_valid, normalize
from algorithms.ippo.gate_stats import wilcoxon_one_sided_less, win_rate

REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Frozen constants (spec 7).  Do not edit without a versioned decision.
# ---------------------------------------------------------------------------
DEV_SEEDS = frozenset(range(66501, 66509))
FINAL_SEEDS = frozenset(range(77501, 77511))
ALL_KNOWN_SEEDS = DEV_SEEDS | FINAL_SEEDS

ANCHOR_METHODS = (
    "fixed",
    "senior",
    "ippo_v8_ep160",
    "mappo_cooperative_ep160",
)
ANCHOR_TIEBREAK_ORDER = (
    "senior",
    "mappo_cooperative_ep160",
    "ippo_v8_ep160",
    "fixed",
)

BOOTSTRAP_B = 100_000
BOOTSTRAP_SEED = 20260806
ALPHA = 0.05
MAIN_MIN_RELATIVE_IMPROVEMENT = 0.05
MIN_WIN_RATE = 0.70
MIN_VALID_BOOTSTRAP_RATIO = 0.90

SECONDARY_TRAVEL_BOUND_S = 1.0
SECONDARY_QUEUE_BOUND_VEH = 0.005
SECONDARY_FUEL_BOUND_L_PER_100KM = 0.05
SECONDARY_THROUGHPUT_LCB = 0.98
SECONDARY_RATIO_UCB = 1.05
END_WAITING_ZERO_ANCHOR_UCB_S_PER_DEPARTED = 5.0
END_QUEUE_ZERO_ANCHOR_UCB_VEH = 0.05

SAFETY_K = 1000.0
SAFETY_THETA_B_PER_1000 = 100.0
SAFETY_RR_UCB = 1.10
SAFETY_RD_UCB_PER_1000 = 10.0

FINAL_PT_PATH = REPO_ROOT / "algorithms" / "coslight" / "runs" / "vrc" / "step_b" / "final.pt"

MANIFEST_REQUIRED_KEYS = (
    "schema_version",
    "repository_commit",
    "repository_dirty",
    "frozen_seeds",
    "selected_anchor_id",
    "bootstrap",
    "final_checkpoint_sha256",
    "artifacts",
    "m0",
    "dev_rehearsal",
    "final_evaluation",
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _ceil_win_requirement(n: int) -> int:
    return int(math.ceil(MIN_WIN_RATE * n))


def _median(values: Sequence[float]) -> Optional[float]:
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    return float(statistics.median(values))


def _mean(values: Sequence[float]) -> Optional[float]:
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    return float(sum(values) / len(values))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str, cwd: Path = REPO_ROOT) -> str:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()


def _repo_dirty(cwd: Path = REPO_ROOT) -> bool:
    return bool(
        subprocess.run(
            ["git", "-C", str(cwd), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
    )


# ---------------------------------------------------------------------------
# Run loading / normalization
# ---------------------------------------------------------------------------
OFFICIAL_METRIC_ALIASES = {
    "fuel_intensity_L_per_100km": "fuel_intensity_l_per_100km",
}


def row_to_unified(row: Mapping[str, Any]) -> Dict[str, Any]:
    """Flatten an evaluation row (official_metrics merged) into schema keys."""
    merged = dict(row)
    official = row.get("official_metrics")
    if isinstance(official, Mapping):
        for key, value in official.items():
            merged[key] = value
    for source, target in OFFICIAL_METRIC_ALIASES.items():
        if source in merged:
            merged[target] = merged[source]
            merged.pop(source, None)
    # Fuel may be absent entirely when emission output is disabled; represent
    # it as None so the schema records availability=missing but stays valid.
    if "fuel_intensity_l_per_100km" not in merged:
        merged["fuel_intensity_l_per_100km"] = None
    for key in ("method", "seed"):
        if key not in merged:
            raise KeyError(f"run row missing {key!r}")
    return merged


def load_runs(
    runs_dir: Path,
    *,
    methods: Sequence[str],
    seeds: Sequence[int],
    require_all: bool = True,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """Load and normalize per-seed run JSONs from ``<method>_seed<seed>.json``."""
    runs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    problems: list[str] = []
    for method in methods:
        by_seed: Dict[int, Dict[str, Any]] = {}
        for seed in seeds:
            path = runs_dir / f"{method}_seed{seed}.json"
            if not path.exists():
                if require_all:
                    problems.append(f"missing run file: {path.name}")
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                problems.append(f"unparseable {path.name}: {exc}")
                continue
            row = row_to_unified(raw)
            norm = normalize(row)
            if not is_valid(norm):
                problems.append(
                    f"{path.name} INVALID: " + "; ".join(norm["invalid_reasons"])
                )
            by_seed[int(seed)] = norm
        runs[method] = by_seed
    return runs, problems


def per_seed_metric(run: Mapping[str, Any]) -> float:
    return float(run["all_waiting_total_s"]) / float(run["departed_count"])


def pooled_metric(runs: Mapping[int, Mapping[str, Any]]) -> float:
    total_waiting = sum(float(run["all_waiting_total_s"]) for run in runs.values())
    total_departed = sum(float(run["departed_count"]) for run in runs.values())
    return total_waiting / total_departed


def run_column(
    runs: Mapping[int, Mapping[str, Any]], field: str
) -> list[float]:
    return [float(runs[seed][field]) for seed in sorted(runs)]


# ---------------------------------------------------------------------------
# Paired seed-cluster bootstrap (spec 3)
# ---------------------------------------------------------------------------
def paired_cluster_bootstrap(
    v_numerators: Sequence[float],
    v_denominators: Sequence[float],
    a_numerators: Sequence[float],
    a_denominators: Sequence[float],
    *,
    k: float = 1.0,
    statistic: str = "ratio",
    b: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = ALPHA,
) -> Dict[str, Any]:
    """Cluster bootstrap over seed pairs for ratio / rate-difference gates.

    Each resample draws n seed pairs with replacement; within a resample the
    cluster aggregates (K, E) for both controllers before forming the
    statistic.  Resamples with a zero denominator (or zero anchor rate for a
    ratio) are skipped; fewer than 90% valid resamples makes the gate
    INVALID.
    """
    if statistic not in ("ratio", "difference"):
        raise ValueError(f"statistic must be ratio|difference, got {statistic!r}")
    nums_v = [float(x) for x in v_numerators]
    dens_v = [float(x) for x in v_denominators]
    nums_a = [float(x) for x in a_numerators]
    dens_a = [float(x) for x in a_denominators]
    n = len(nums_v)
    if not (
        n
        and len(dens_v) == n
        and len(nums_a) == n
        and len(dens_a) == n
    ):
        return {
            "status": "invalid",
            "reason": "seed pair lengths must be equal and non-empty",
        }
    rng = np.random.default_rng(seed)
    values: list[float] = []
    skipped = 0
    for _ in range(b):
        idx = rng.integers(0, n, size=n)
        sv = sum(nums_v[i] for i in idx)
        ev = sum(dens_v[i] for i in idx)
        sa = sum(nums_a[i] for i in idx)
        ea = sum(dens_a[i] for i in idx)
        if ev <= 0 or ea <= 0:
            skipped += 1
            continue
        rv = k * sv / ev
        ra = k * sa / ea
        if statistic == "ratio":
            if ra == 0:
                skipped += 1
                continue
            values.append(rv / ra)
        else:
            values.append(rv - ra)
    if len(values) < MIN_VALID_BOOTSTRAP_RATIO * b:
        return {
            "status": "invalid",
            "reason": (
                f"valid resamples {len(values)}/{b} below "
                f"{MIN_VALID_BOOTSTRAP_RATIO:.0%}"
            ),
            "valid_resamples": len(values),
            "skipped": skipped,
            "b": b,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "status": "ok",
        "b": b,
        "seed": seed,
        "valid_resamples": len(values),
        "skipped": skipped,
        "statistic": statistic,
        "point": float(np.median(arr)),
        "ucb95": float(np.quantile(arr, 1.0 - alpha)),
        "lcb95": float(np.quantile(arr, alpha)),
    }


def cluster_bootstrap_mean_diff(
    v_values: Sequence[float],
    a_values: Sequence[float],
    *,
    b: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = ALPHA,
) -> Dict[str, Any]:
    """Bootstrap the paired mean difference over seed pairs."""
    v = [float(x) for x in v_values]
    a = [float(x) for x in a_values]
    if not v or len(v) != len(a):
        return {"status": "invalid", "reason": "unequal or empty values"}
    diffs = [x - y for x, y in zip(v, a)]
    rng = np.random.default_rng(seed)
    n = len(diffs)
    values = [
        float(np.mean([diffs[i] for i in rng.integers(0, n, size=n)]))
        for _ in range(b)
    ]
    arr = np.asarray(values, dtype=np.float64)
    return {
        "status": "ok",
        "b": b,
        "seed": seed,
        "point": float(np.mean(diffs)),
        "ucb95": float(np.quantile(arr, 1.0 - alpha)),
        "lcb95": float(np.quantile(arr, alpha)),
    }


def cluster_bootstrap_pooled_rate(
    numerators: Sequence[float],
    denominators: Sequence[float],
    *,
    k: float = 1.0,
    b: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = ALPHA,
) -> Dict[str, Any]:
    """Bootstrap a single-arm pooled rate (used by zero-anchor absolutes)."""
    nums = [float(x) for x in numerators]
    dens = [float(x) for x in denominators]
    n = len(nums)
    if not n or len(dens) != n:
        return {"status": "invalid", "reason": "unequal or empty values"}
    rng = np.random.default_rng(seed)
    values: list[float] = []
    skipped = 0
    for _ in range(b):
        idx = rng.integers(0, n, size=n)
        total = sum(nums[i] for i in idx)
        expo = sum(dens[i] for i in idx)
        if expo <= 0:
            skipped += 1
            continue
        values.append(k * total / expo)
    if len(values) < MIN_VALID_BOOTSTRAP_RATIO * b:
        return {
            "status": "invalid",
            "reason": f"valid resamples {len(values)}/{b} below threshold",
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "status": "ok",
        "b": b,
        "seed": seed,
        "point": k * sum(nums) / sum(dens),
        "ucb95": float(np.quantile(arr, 1.0 - alpha)),
        "lcb95": float(np.quantile(arr, alpha)),
    }


def cluster_bootstrap_mean(
    values: Sequence[float],
    *,
    b: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = ALPHA,
) -> Dict[str, Any]:
    """Bootstrap the seed-mean of a single-arm per-seed value."""
    vals = [float(x) for x in values]
    if not vals:
        return {"status": "invalid", "reason": "empty values"}
    rng = np.random.default_rng(seed)
    n = len(vals)
    samples = [
        float(np.mean([vals[i] for i in rng.integers(0, n, size=n)]))
        for _ in range(b)
    ]
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "status": "ok",
        "b": b,
        "seed": seed,
        "point": float(np.mean(vals)),
        "ucb95": float(np.quantile(arr, 1.0 - alpha)),
        "lcb95": float(np.quantile(arr, alpha)),
    }


# ---------------------------------------------------------------------------
# H1 gates
# ---------------------------------------------------------------------------
def evaluate_main_h1(
    vrc_values: Sequence[float],
    anchor_values: Sequence[float],
    *,
    required_wins: Optional[int] = None,
) -> Dict[str, Any]:
    """Main competitiveness H1 (spec 2.2): 3 conditions on paired seeds."""
    vrc = [float(v) for v in vrc_values]
    anchor = [float(a) for a in anchor_values]
    n = min(len(vrc), len(anchor))
    vrc, anchor = vrc[:n], anchor[:n]
    diffs = [v - a for v, a in zip(vrc, anchor)]
    p_value, method = wilcoxon_one_sided_less(diffs)
    wins, ties, losses = win_rate(vrc, anchor)
    relative = [
        (a - v) / a for v, a in zip(vrc, anchor) if a != 0.0
    ]
    median_rel = _median(relative)
    req = required_wins if required_wins is not None else _ceil_win_requirement(n)
    passed = (
        wins >= req
        and p_value < ALPHA
        and median_rel is not None
        and median_rel >= MAIN_MIN_RELATIVE_IMPROVEMENT
    )
    return {
        "status": "pass" if passed else "fail",
        "valid_pairs": n,
        "required_wins": req,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": (wins / n) if n else None,
        "p_value": p_value,
        "wilcoxon_method": method,
        "median_relative_improvement": median_rel,
        "mean_relative_improvement": _mean(relative),
        "required_relative_improvement": MAIN_MIN_RELATIVE_IMPROVEMENT,
    }


def evaluate_nocollab_h1(
    vrc_values: Sequence[float],
    nocollab_values: Sequence[float],
    *,
    required_wins: Optional[int] = None,
) -> Dict[str, Any]:
    """Second main H1 (spec 2.3): causality of V2X collaboration."""
    vrc = [float(v) for v in vrc_values]
    nocollab = [float(v) for v in nocollab_values]
    n = min(len(vrc), len(nocollab))
    vrc, nocollab = vrc[:n], nocollab[:n]
    diffs = [v - c for v, c in zip(vrc, nocollab)]
    p_value, method = wilcoxon_one_sided_less(diffs)
    wins, ties, losses = win_rate(vrc, nocollab)
    mean_diff = _mean(diffs)
    req = required_wins if required_wins is not None else _ceil_win_requirement(n)
    passed = (
        wins >= req
        and p_value < ALPHA
        and mean_diff is not None
        and mean_diff < 0.0
    )
    return {
        "status": "pass" if passed else "fail",
        "valid_pairs": n,
        "required_wins": req,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate": (wins / n) if n else None,
        "p_value": p_value,
        "wilcoxon_method": method,
        "mean_difference_vrc_minus_nocollab": mean_diff,
    }


# ---------------------------------------------------------------------------
# Secondary and safety gates
# ---------------------------------------------------------------------------
def _gate_result(
    metric: str,
    bootstrap: Dict[str, Any],
    *,
    side: str,
    bound: float,
) -> Dict[str, Any]:
    if bootstrap.get("status") != "ok":
        return {
            "metric": metric,
            "status": "invalid",
            "reason": bootstrap.get("reason", "bootstrap invalid"),
            "bound": bound,
            "side": side,
        }
    value = bootstrap["ucb95"] if side == "ucb" else bootstrap["lcb95"]
    ok = value <= bound if side == "ucb" else value >= bound
    return {
        "metric": metric,
        "status": "pass" if ok else "fail",
        "side": side,
        "bound": bound,
        "point": bootstrap["point"],
        "ucb95": bootstrap["ucb95"],
        "lcb95": bootstrap["lcb95"],
        "valid_resamples": bootstrap.get("valid_resamples"),
    }


def _safety_available(run: Mapping[str, Any]) -> bool:
    availability = run.get("availability") or {}
    return (
        availability.get("emergency_braking_event_count") == "available"
        and availability.get("passage_count") == "available"
    )


def evaluate_safety_gate(
    vrc_runs: Mapping[int, Mapping[str, Any]],
    anchor_runs: Mapping[int, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Two-tier emergency-braking gate (spec 2.5), aggregate raw counts."""
    seeds = sorted(set(vrc_runs) & set(anchor_runs))
    if not seeds:
        return {
            "metric": "emergency_braking",
            "status": "invalid",
            "reason": "no paired seeds",
        }
    unavailable = [
        seed
        for seed in seeds
        if not _safety_available(vrc_runs[seed])
        or not _safety_available(anchor_runs[seed])
    ]
    if unavailable:
        return {
            "metric": "emergency_braking",
            "status": "invalid",
            "reason": "exposure/event availability N/A for seeds: "
            + ", ".join(str(seed) for seed in unavailable),
        }
    k_v = [float(vrc_runs[s]["emergency_braking_event_count"]) for s in seeds]
    e_v = [float(vrc_runs[s]["passage_count"]) for s in seeds]
    k_a = [float(anchor_runs[s]["emergency_braking_event_count"]) for s in seeds]
    e_a = [float(anchor_runs[s]["passage_count"]) for s in seeds]
    anchor_rate = (
        SAFETY_K * sum(k_a) / sum(e_a) if sum(e_a) > 0 else 0.0
    )
    tier = "high" if anchor_rate >= SAFETY_THETA_B_PER_1000 else "low"
    if tier == "high":
        boot = paired_cluster_bootstrap(
            k_v, e_v, k_a, e_a, k=1.0, statistic="ratio"
        )
        result = _gate_result("emergency_braking", boot, side="ucb", bound=SAFETY_RR_UCB)
    else:
        boot = paired_cluster_bootstrap(
            k_v, e_v, k_a, e_a, k=SAFETY_K, statistic="difference"
        )
        result = _gate_result(
            "emergency_braking", boot, side="ucb", bound=SAFETY_RD_UCB_PER_1000
        )
    result["tier"] = tier
    result["anchor_rate_per_1000"] = anchor_rate
    result["anchor_events_total"] = int(sum(k_a))
    result["anchor_passages_total"] = int(sum(e_a))
    result["vrc_events_total"] = int(sum(k_v))
    result["vrc_passages_total"] = int(sum(e_v))
    return result


def evaluate_secondary_gates(
    vrc_runs: Mapping[int, Mapping[str, Any]],
    anchor_runs: Mapping[int, Mapping[str, Any]],
    *,
    fuel_audit: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """All secondary non-inferiority gates (spec 2.4 + 2.6)."""
    seeds = sorted(set(vrc_runs) & set(anchor_runs))
    results: Dict[str, Any] = {}

    def column(runs: Mapping[int, Mapping[str, Any]], field: str) -> list[float]:
        return [float(runs[s][field]) for s in seeds]

    results["avg_travel_time_s"] = _gate_result(
        "avg_travel_time_s",
        cluster_bootstrap_mean_diff(
            column(vrc_runs, "avg_travel_time_s"),
            column(anchor_runs, "avg_travel_time_s"),
        ),
        side="ucb",
        bound=SECONDARY_TRAVEL_BOUND_S,
    )
    results["avg_queue_length_veh"] = _gate_result(
        "avg_queue_length_veh",
        cluster_bootstrap_mean_diff(
            column(vrc_runs, "avg_queue_length_veh"),
            column(anchor_runs, "avg_queue_length_veh"),
        ),
        side="ucb",
        bound=SECONDARY_QUEUE_BOUND_VEH,
    )

    # Fuel gate activates only after the four-check audit passes.
    fuel_status = (fuel_audit or {}).get("status")
    if fuel_status != "pass":
        results["fuel_intensity_l_per_100km"] = {
            "metric": "fuel_intensity_l_per_100km",
            "status": "invalid",
            "reason": f"fuel audit status={fuel_status!r} is not pass; "
            "fuel gate disabled until a versioned delta decision",
        }
    else:
        v_fuel = column(vrc_runs, "fuel_intensity_l_per_100km")
        a_fuel = column(anchor_runs, "fuel_intensity_l_per_100km")
        if any(v is None or a is None for v, a in zip(v_fuel, a_fuel)):
            results["fuel_intensity_l_per_100km"] = {
                "metric": "fuel_intensity_l_per_100km",
                "status": "invalid",
                "reason": "fuel intensity missing on a paired seed",
            }
        else:
            results["fuel_intensity_l_per_100km"] = _gate_result(
                "fuel_intensity_l_per_100km",
                cluster_bootstrap_mean_diff(v_fuel, a_fuel),
                side="ucb",
                bound=SECONDARY_FUEL_BOUND_L_PER_100KM,
            )

    results["throughput"] = _gate_result(
        "throughput",
        paired_cluster_bootstrap(
            column(vrc_runs, "arrived_count"),
            column(vrc_runs, "simulation_duration_s"),
            column(anchor_runs, "arrived_count"),
            column(anchor_runs, "simulation_duration_s"),
            statistic="ratio",
        ),
        side="lcb",
        bound=SECONDARY_THROUGHPUT_LCB,
    )
    results["unfinished_waiting_per_departed"] = _gate_result(
        "unfinished_waiting_per_departed",
        paired_cluster_bootstrap(
            column(vrc_runs, "unfinished_waiting_total_s"),
            column(vrc_runs, "departed_count"),
            column(anchor_runs, "unfinished_waiting_total_s"),
            column(anchor_runs, "departed_count"),
            statistic="ratio",
        ),
        side="ucb",
        bound=SECONDARY_RATIO_UCB,
    )

    # End-of-sim backlogs: ratio gate, or frozen zero-anchor absolute gate.
    anchor_end_waiting = sum(column(anchor_runs, "end_waiting_total_s"))
    if anchor_end_waiting == 0:
        results["end_waiting_per_departed"] = _gate_result(
            "end_waiting_per_departed",
            cluster_bootstrap_pooled_rate(
                column(vrc_runs, "end_waiting_total_s"),
                column(vrc_runs, "departed_count"),
            ),
            side="ucb",
            bound=END_WAITING_ZERO_ANCHOR_UCB_S_PER_DEPARTED,
        )
        results["end_waiting_per_departed"]["zero_anchor"] = True
    else:
        results["end_waiting_per_departed"] = _gate_result(
            "end_waiting_per_departed",
            paired_cluster_bootstrap(
                column(vrc_runs, "end_waiting_total_s"),
                column(vrc_runs, "departed_count"),
                column(anchor_runs, "end_waiting_total_s"),
                column(anchor_runs, "departed_count"),
                statistic="ratio",
            ),
            side="ucb",
            bound=SECONDARY_RATIO_UCB,
        )

    anchor_end_queue_pooled = sum(column(anchor_runs, "end_queue_veh"))
    if anchor_end_queue_pooled == 0:
        results["end_queue_veh"] = _gate_result(
            "end_queue_veh",
            cluster_bootstrap_mean(column(vrc_runs, "end_queue_veh")),
            side="ucb",
            bound=END_QUEUE_ZERO_ANCHOR_UCB_VEH,
        )
        results["end_queue_veh"]["zero_anchor"] = True
    else:
        results["end_queue_veh"] = _gate_result(
            "end_queue_veh",
            paired_cluster_bootstrap(
                column(vrc_runs, "end_queue_veh"),
                column(vrc_runs, "departed_count"),
                column(anchor_runs, "end_queue_veh"),
                column(anchor_runs, "departed_count"),
                statistic="ratio",
            ),
            side="ucb",
            bound=SECONDARY_RATIO_UCB,
        )
    return results


def overall_verdict(
    *,
    h1: Mapping[str, Any],
    nocollab: Mapping[str, Any],
    secondary: Mapping[str, Any],
    safety: Mapping[str, Any],
    m0_status: str = "pass",
) -> Dict[str, Any]:
    """Intersection-union verdict (spec 3): PASS / FAIL / INVALID."""
    if m0_status != "pass":
        return {
            "status": "INVALID",
            "reason": f"M0 status is {m0_status!r}; acceptance cannot conclude",
        }
    gates = dict(secondary)
    gates["emergency_braking"] = safety
    invalid = [
        name for name, gate in gates.items() if gate.get("status") == "invalid"
    ]
    if invalid:
        return {
            "status": "INVALID",
            "reason": "mandatory gates INVALID: " + ", ".join(sorted(invalid)),
        }
    failed = [
        name
        for name, gate in gates.items()
        if gate.get("status") == "fail"
    ]
    if h1.get("status") != "pass" or nocollab.get("status") != "pass":
        failed.extend(
            name
            for name, gate in (("main_h1", h1), ("nocollab_h1", nocollab))
            if gate.get("status") != "pass"
        )
    if failed:
        return {
            "status": "FAIL",
            "reason": "failed gates: " + ", ".join(sorted(failed)),
        }
    return {"status": "PASS", "reason": None}


# ---------------------------------------------------------------------------
# Anchor selection
# ---------------------------------------------------------------------------
def select_anchor(
    runs: Mapping[str, Mapping[int, Mapping[str, Any]]],
    methods: Sequence[str] = ANCHOR_METHODS,
) -> Dict[str, Any]:
    """Frozen tie-break: pooled lowest, then median, then fixed order."""
    candidates = [method for method in methods if runs.get(method)]
    rows: list[Dict[str, Any]] = []
    for method in candidates:
        by_seed = runs[method]
        if not by_seed:
            continue
        per_seed = [per_seed_metric(run) for run in by_seed.values()]
        rows.append(
            {
                "method": method,
                "pooled_m": pooled_metric(by_seed),
                "median_m": _median(per_seed),
                "mean_m": _mean(per_seed),
                "per_seed_m": {
                    str(seed): per_seed_metric(by_seed[seed])
                    for seed in sorted(by_seed)
                },
            }
        )
    if not rows:
        raise ValueError("no anchor candidates with runs")
    rows.sort(key=lambda row: row["pooled_m"])
    best_pooled = rows[0]["pooled_m"]
    tied = [
        row for row in rows if abs(row["pooled_m"] - best_pooled) <= 1e-9
    ]
    if len(tied) > 1:
        medians = {row["method"]: row["median_m"] for row in tied}
        valid_medians = {
            method: value for method, value in medians.items() if value is not None
        }
        if valid_medians:
            best_median = min(valid_medians.values())
            tied = [
                row
                for row in tied
                if row["median_m"] == best_median
            ]
    if len(tied) > 1:
        tied = [
            row
            for row in tied
            if row["method"]
            == min(
                (
                    method
                    for method in ANCHOR_TIEBREAK_ORDER
                    if method in {row["method"] for row in tied}
                ),
                key=ANCHOR_TIEBREAK_ORDER.index,
            )
        ]
    winner = tied[0]
    return {
        "selected": winner["method"],
        "pooled_m": winner["pooled_m"],
        "median_m": winner["median_m"],
        "candidates": rows,
        "tiebreak_applied": len(tied) < len(rows) or any(
            row["method"] != winner["method"] and abs(row["pooled_m"] - winner["pooled_m"]) <= 1e-9
            for row in rows
        ),
    }


# ---------------------------------------------------------------------------
# M0 audit assembly
# ---------------------------------------------------------------------------
def audit_m0(
    *,
    runs_dir: Path,
    wiring: Mapping[str, Any],
    fuel_audit: Mapping[str, Any],
    methods: Sequence[str],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """Assemble the M0 gate from wiring audit + fuel audit + run evidence.

    Wiring and fuel audit are evidence inputs; the decisive checks are run
    data (schema validity, exposure availability, observed frame interval).
    """
    runs, problems = load_runs(
        runs_dir, methods=methods, seeds=seeds, require_all=False
    )
    wiring_rows = wiring.get("methods") or {}
    method_status: Dict[str, Any] = {}
    schema_invalid: list[str] = []
    exposure_missing: list[str] = []
    interval_bad: list[str] = []
    for method in methods:
        by_seed = runs.get(method) or {}
        valid_seeds = [s for s in seeds if s in by_seed]
        method_status[method] = {
            "run_files": len(valid_seeds),
            "expected": len(seeds),
            "wiring_status": (wiring_rows.get(method) or {}).get("status"),
            "observer_interval_s": (wiring_rows.get(method) or {}).get(
                "observer_interval_s"
            ),
        }
        for seed in seeds:
            run = by_seed.get(seed)
            if run is None:
                schema_invalid.append(f"{method}_seed{seed}: missing run")
                continue
            if not is_valid(run):
                schema_invalid.append(
                    f"{method}_seed{seed}: " + "; ".join(run["invalid_reasons"])
                )
            availability = run.get("availability") or {}
            for field in ("emergency_braking_event_count", "passage_count"):
                if availability.get(field) != "available":
                    exposure_missing.append(f"{method}_seed{seed}:{field}")
            interval = run.get("ai_frame_interval_seconds")
            if interval is None or abs(float(interval) - 1.0) > 1e-9:
                interval_bad.append(f"{method}_seed{seed}:{interval}")

    wiring_ok = all(
        (method_status[m].get("wiring_status") == "ok") for m in methods
    )
    schema_ok = not schema_invalid
    exposure_ok = not exposure_missing
    interval_ok = not interval_bad
    fuel_ok = bool(fuel_audit and fuel_audit.get("status") == "pass")
    passed = wiring_ok and schema_ok and exposure_ok and interval_ok and fuel_ok
    return {
        "status": "pass" if passed else "fail",
        "checks": {
            "wiring": wiring_ok,
            "schema": schema_ok,
            "exposure": exposure_ok,
            "observer_interval_1s": interval_ok,
            "fuel_four_checks": fuel_ok,
        },
        "fuel_audit_status": (fuel_audit or {}).get("status"),
        "wiring_problems": [
            f"{m}: {method_status[m].get('wiring_status')}"
            for m in methods
            if method_status[m].get("wiring_status") != "ok"
        ],
        "schema_invalid": schema_invalid,
        "exposure_missing": exposure_missing,
        "interval_violations": interval_bad,
        "methods": method_status,
    }


# ---------------------------------------------------------------------------
# Rehearsal verdict (Task G)
# ---------------------------------------------------------------------------
def rehearsal_verdict(
    *,
    m0: Mapping[str, Any],
    h1: Mapping[str, Any],
    nocollab: Mapping[str, Any],
    secondary: Mapping[str, Any],
    safety: Mapping[str, Any],
) -> Dict[str, Any]:
    """Task G verdict: READY_FOR_FINAL or DEV_BLOCKED with reasons."""
    reasons: list[str] = []
    if m0.get("status") != "pass":
        reasons.append(f"M0 not pass ({m0.get('status')})")
    invalid = [
        name
        for name, gate in {**secondary, "emergency_braking": safety}.items()
        if gate.get("status") == "invalid"
    ]
    if invalid:
        reasons.append("INVALID gates: " + ", ".join(sorted(invalid)))
    median_rel = (h1.get("median_relative_improvement") or 0.0)
    if not (median_rel > 0.0):
        reasons.append("dev main H1 median relative improvement <= 0")
    mean_diff = nocollab.get("mean_difference_vrc_minus_nocollab")
    if mean_diff is None or not (mean_diff < 0.0):
        reasons.append("dev NoCollab mean(VRC-NoCollab) >= 0")
    verdict = "READY_FOR_FINAL" if not reasons else "DEV_BLOCKED"
    return {
        "rehearsal_verdict": verdict,
        "reasons": reasons,
        "m0_status": m0.get("status"),
        "dev_main_median_relative_improvement": median_rel,
        "dev_nocollab_mean_difference": mean_diff,
    }


# ---------------------------------------------------------------------------
# Manifest (Task H)
# ---------------------------------------------------------------------------
def _file_sha256_or_none(path: Path) -> Optional[str]:
    try:
        return _sha256(path)
    except OSError:
        return None


def build_manifest(
    *,
    selected_anchor: Mapping[str, Any],
    rehearsal: Mapping[str, Any],
    m0: Mapping[str, Any],
    fuel_audit: Mapping[str, Any],
    wiring: Mapping[str, Any],
    bootstrap_seed: int = BOOTSTRAP_SEED,
    bootstrap_b: int = BOOTSTRAP_B,
) -> Dict[str, Any]:
    """Build the preregistration manifest (spec 5 + plan Task H)."""
    commit = _git("rev-parse", "HEAD")
    dirty = _repo_dirty()

    def anchor_hash(method: str) -> Optional[str]:
        if method == "fixed":
            return None
        if method == "senior":
            return "pinned-ref:2df19c3ac3bda831d1dbec3a5c2f50f216f4b652"
        if method == "ippo_v8_ep160":
            return _file_sha256_or_none(
                REPO_ROOT
                / "algorithms"
                / "ippo"
                / "runs"
                / "v8_full160_pair3_step01"
                / "ippo_v8_20tls_ep160.pt"
            )
        if method == "mappo_cooperative_ep160":
            return _file_sha256_or_none(
                REPO_ROOT
                / "algorithms"
                / "mappo"
                / "runs"
                / "cooperative_mappo_v1"
                / "full_baseline_20tls_ep160_seed95501_step01"
                / "global"
                / "cooperative_mappo_ep160.pt"
            )
        return None

    artifacts = {
        "network": _file_sha256_or_none(
            REPO_ROOT
            / "data"
            / "maps"
            / "sumo"
            / "generated"
            / "network"
            / "TotalMap_20.signals.net.xml"
        ),
        "baseline_routes": _file_sha256_or_none(
            REPO_ROOT
            / "data"
            / "maps"
            / "sumo"
            / "generated"
            / "traffic"
            / "global"
            / "off_peak"
            / "routes.rou.xml"
        ),
        "session_generator": _file_sha256_or_none(
            REPO_ROOT / "simulation" / "sumo" / "session.py"
        ),
        "metric_collector": _file_sha256_or_none(
            REPO_ROOT / "algorithms" / "evaluation" / "collector.py"
        ),
        "gate_stats": _file_sha256_or_none(
            REPO_ROOT / "algorithms" / "ippo" / "gate_stats.py"
        ),
        "preregistration_vrc": _file_sha256_or_none(
            REPO_ROOT / "algorithms" / "evaluation" / "preregistration_vrc.py"
        ),
        "unified_schema": _file_sha256_or_none(
            REPO_ROOT / "algorithms" / "evaluation" / "unified_schema.py"
        ),
        "technical_spec": _file_sha256_or_none(
            REPO_ROOT
            / "docs"
            / "superpowers"
            / "specs"
            / "2026-08-06-vrc-preregistration-design.md"
        ),
    }
    try:
        from algorithms.coslight.vrc_integration_audit import v2x_config_hash

        v2x = v2x_config_hash(capability_seed=1, network_seed=1_066_501)
    except Exception as exc:  # noqa: BLE001
        v2x = {"hex": None, "error": str(exc)}

    return {
        "schema_version": 1,
        "repository_commit": commit,
        "repository_dirty": dirty,
        "frozen_seeds": {
            "dev": sorted(DEV_SEEDS),
            "final": sorted(FINAL_SEEDS),
        },
        "selected_anchor_id": selected_anchor.get("selected"),
        "anchor_candidate_hashes": {
            method: anchor_hash(method) for method in ANCHOR_METHODS
        },
        "bootstrap": {
            "b": bootstrap_b,
            "seed": bootstrap_seed,
            "alpha": ALPHA,
            "min_valid_ratio": MIN_VALID_BOOTSTRAP_RATIO,
        },
        "final_checkpoint_sha256": _file_sha256_or_none(FINAL_PT_PATH),
        "artifacts": artifacts,
        "v2x_config_hash": v2x.get("hex"),
        "m0": {
            "status": m0.get("status"),
            "checks": m0.get("checks"),
            "fuel_audit_status": fuel_audit.get("status"),
            "wiring": {
                m: (wiring.get("methods") or {}).get(m, {}).get("status")
                for m in ANCHOR_METHODS + ("vrc_full", "vrc_nocollab")
            },
        },
        "dev_rehearsal": {
            "verdict": rehearsal.get("rehearsal_verdict"),
            "reasons": rehearsal.get("reasons"),
            "report_sha256": _file_sha256_or_none(
                REPO_ROOT
                / "algorithms"
                / "evaluation"
                / "runs"
                / "vrc_m0_dev"
                / "dev_rehearsal_report.json"
            ),
        },
        "final_evaluation": {
            "output_sha256": "pending",
            "seeds": sorted(FINAL_SEEDS),
        },
        "run_commands": {
            "fixed": (
                "python -m algorithms.maxpressure_benchmark.evaluate "
                "--methods fixed --seeds 66501..66508 --workers 8 --duration 300 "
                "--intersections 20 --period off_peak --step-length 0.1"
            ),
            "senior": (
                "python -m algorithms.maxpressure_benchmark.evaluate "
                "--methods senior --seeds 66501..66508 --workers 8 --duration 300 "
                "--intersections 20 --period off_peak --step-length 0.1"
            ),
            "ippo_v8_ep160": (
                "python algorithms/ippo/evaluate_ckpt.py "
                "algorithms/ippo/runs/v8_full160_pair3_step01/ippo_v8_20tls_ep160.pt "
                "--seeds 66501..66508 --duration 300 --action-interval 15 "
                "--step-length 0.1"
            ),
            "mappo_cooperative_ep160": (
                "python algorithms/mappo/evaluate_checkpoint.py --checkpoint "
                "algorithms/mappo/runs/cooperative_mappo_v1/"
                "full_baseline_20tls_ep160_seed95501_step01/global/"
                "cooperative_mappo_ep160.pt --seeds 66501..66508 --workers 8 "
                "--duration 300 --period off_peak --step-length 0.1 "
                "--preset xiongan_20"
            ),
            "vrc_full": (
                "python -m algorithms.coslight.evaluate --methods model "
                "--checkpoint algorithms/coslight/runs/vrc/step_b/final.pt "
                "--seed 66500 --episodes 8 --workers 8 --duration 300 "
                "--period off_peak --intersections 20 --top-k 5 --step-length 0.1 "
                "--ai-frame-interval 1.0 --vrc-mode real --v2x-penetration 0.6 "
                "--v2x-paired-seeds --v2x-default-latency-ms 100 "
                "--v2x-latency-jitter-ms 50 --v2x-drop-rate 0.05 --vrc-ttl-s 10.0"
            ),
            "vrc_nocollab": (
                "python -m algorithms.coslight.evaluate --methods model "
                "--checkpoint algorithms/coslight/runs/vrc/step_b/final.pt "
                "--seed 66500 --episodes 8 --workers 8 --duration 300 "
                "--period off_peak --intersections 20 --top-k 5 --step-length 0.1 "
                "--ai-frame-interval 1.0 --vrc-mode nocollab"
            ),
        },
    }


def validate_manifest(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    """Recompute hashes and compare against the manifest (Task H step 4)."""
    missing_keys = [key for key in MANIFEST_REQUIRED_KEYS if key not in manifest]
    if missing_keys:
        return {"valid": False, "errors": [f"missing keys: {missing_keys}"]}
    errors: list[str] = []
    if manifest.get("repository_dirty") is True:
        errors.append("repository_dirty is true at build time")
    artifacts = manifest.get("artifacts") or {}
    current = {
        "network": _file_sha256_or_none(
            REPO_ROOT / "data" / "maps" / "sumo" / "generated" / "network" / "TotalMap_20.signals.net.xml"
        ),
        "baseline_routes": _file_sha256_or_none(
            REPO_ROOT / "data" / "maps" / "sumo" / "generated" / "traffic" / "global" / "off_peak" / "routes.rou.xml"
        ),
        "session_generator": _file_sha256_or_none(
            REPO_ROOT / "simulation" / "sumo" / "session.py"
        ),
        "metric_collector": _file_sha256_or_none(
            REPO_ROOT / "algorithms" / "evaluation" / "collector.py"
        ),
        "gate_stats": _file_sha256_or_none(
            REPO_ROOT / "algorithms" / "ippo" / "gate_stats.py"
        ),
        "preregistration_vrc": _file_sha256_or_none(
            REPO_ROOT / "algorithms" / "evaluation" / "preregistration_vrc.py"
        ),
        "unified_schema": _file_sha256_or_none(
            REPO_ROOT / "algorithms" / "evaluation" / "unified_schema.py"
        ),
        "technical_spec": _file_sha256_or_none(
            REPO_ROOT / "docs" / "superpowers" / "specs" / "2026-08-06-vrc-preregistration-design.md"
        ),
    }
    for key, expected in artifacts.items():
        if key not in current:
            continue
        if current[key] != expected:
            errors.append(f"artifact {key} hash changed")
    if manifest.get("final_evaluation", {}).get("output_sha256") != "pending":
        errors.append("final evaluation output is no longer pending")
    if manifest.get("repository_commit") != _git("rev-parse", "HEAD"):
        errors.append("repository_commit changed")
    if _repo_dirty():
        errors.append("repository is dirty during validation")
    return {"valid": not errors, "errors": errors}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start, end = token.split("-", 1)
            seeds.extend(range(int(start), int(end) + 1))
        else:
            seeds.append(int(token))
    return seeds


def _guard_dev_seeds(seeds: Sequence[int]) -> None:
    final_hit = sorted(set(seeds) & FINAL_SEEDS)
    if final_hit:
        raise SystemExit(
            "REFUSED: final seeds must never run in dev mode: "
            + ", ".join(str(seed) for seed in final_hit)
        )
    unknown = sorted(set(seeds) - ALL_KNOWN_SEEDS)
    if unknown:
        raise SystemExit(
            "REFUSED: seeds outside frozen sets: "
            + ", ".join(str(seed) for seed in unknown)
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="VRC pre-registration statistics (Task D/H)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("normalize-runs", help="flatten raw runs into per-seed schema JSON")
    p.add_argument("--inputs", nargs="+", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seeds", default="66501-66508", help="comma/range list")

    p = sub.add_parser("m0-audit", help="assemble M0 gate from evidence + runs")
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--wiring-audit", type=Path, required=True)
    p.add_argument("--fuel-audit", type=Path, required=True)
    p.add_argument("--methods", nargs="+", default=list(ANCHOR_METHODS) + ["vrc_full", "vrc_nocollab"])
    p.add_argument("--seeds", default="66501-66508")
    p.add_argument("--output", type=Path, required=True)

    p = sub.add_parser("select-anchor", help="select anchor on dev set (frozen tie-break)")
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--methods", nargs="+", default=list(ANCHOR_METHODS))
    p.add_argument("--seeds", default="66501-66508")
    p.add_argument("--output", type=Path, required=True)

    p = sub.add_parser("evaluate-gates", help="compute H1 + secondary + safety gates")
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--vrc", default="vrc_full")
    p.add_argument("--anchor", required=True)
    p.add_argument("--nocollab", default="vrc_nocollab")
    p.add_argument("--fuel-audit", type=Path)
    p.add_argument("--seeds", default="66501-66508")
    p.add_argument("--mode", choices=("dev", "final"), default="dev")
    p.add_argument("--allow-final", action="store_true")
    p.add_argument("--output", type=Path, required=True)

    p = sub.add_parser("dev-rehearsal", help="full dev-set rehearsal report")
    p.add_argument("--runs-dir", type=Path, required=True)
    p.add_argument("--wiring-audit", type=Path, required=True)
    p.add_argument("--fuel-audit", type=Path, required=True)
    p.add_argument("--selected-anchor", type=Path, required=True)
    p.add_argument("--seeds", default="66501-66508")
    p.add_argument("--output-dir", type=Path, required=True)

    p = sub.add_parser("build-manifest", help="build preregistration manifest")
    p.add_argument("--selected-anchor", type=Path, required=True)
    p.add_argument("--rehearsal-report", type=Path, required=True)
    p.add_argument("--m0-audit", type=Path, required=True)
    p.add_argument("--fuel-audit", type=Path, required=True)
    p.add_argument("--wiring-audit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)

    p = sub.add_parser("validate-manifest", help="recompute and verify manifest")
    p.add_argument("--manifest", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.command == "normalize-runs":
        seeds = _parse_seeds(args.seeds)
        _guard_dev_seeds(seeds)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        summary: Dict[str, Any] = {"valid": 0, "invalid": 0, "files": []}
        for input_path in args.inputs:
            data = json.loads(input_path.read_text(encoding="utf-8"))
            rows = data.get("runs") if isinstance(data, dict) else data
            if not isinstance(rows, list):
                rows = [data]
            for row in rows:
                if row.get("status") != "complete":
                    summary.setdefault("failed_rows", []).append(
                        f"{input_path.name}:{row.get(method)}_seed{row.get(seed)}"
                    )
                    continue
                unified = row_to_unified(row)
                norm = normalize(unified)
                method = str(row["method"])
                seed = int(row["seed"])
                out_path = args.out_dir / f"{method}_seed{seed}.json"
                out_path.write_text(
                    json.dumps(norm, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                summary["files"].append(out_path.name)
                if is_valid(norm):
                    summary["valid"] += 1
                else:
                    summary["invalid"] += 1
                    summary.setdefault("invalid_reasons", []).append(
                        f"{method}_seed{seed}: " + "; ".join(norm["invalid_reasons"])
                    )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.command == "m0-audit":
        seeds = _parse_seeds(args.seeds)
        _guard_dev_seeds(seeds)
        wiring = json.loads(args.wiring_audit.read_text(encoding="utf-8"))
        fuel = json.loads(args.fuel_audit.read_text(encoding="utf-8"))
        result = audit_m0(
            runs_dir=args.runs_dir,
            wiring=wiring,
            fuel_audit=fuel,
            methods=tuple(args.methods),
            seeds=seeds,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("m0 status:", result["status"])
        return 0 if result["status"] == "pass" else 1

    if args.command == "select-anchor":
        seeds = _parse_seeds(args.seeds)
        _guard_dev_seeds(seeds)
        runs, problems = load_runs(
            args.runs_dir, methods=tuple(args.methods), seeds=seeds
        )
        if problems:
            print("run problems:", *problems, sep="\n")
            return 1
        result = select_anchor(runs, methods=tuple(args.methods))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("selected anchor:", result["selected"])
        return 0

    if args.command == "evaluate-gates":
        seeds = _parse_seeds(args.seeds)
        _guard_dev_seeds(seeds)
        if args.mode == "final" and not args.allow_final:
            raise SystemExit("REFUSED: final mode requires --allow-final")
        runs, problems = load_runs(
            args.runs_dir,
            methods=(args.vrc, args.anchor, args.nocollab),
            seeds=seeds,
        )
        if problems:
            print("run problems:", *problems, sep="\n")
            return 1
        fuel = (
            json.loads(args.fuel_audit.read_text(encoding="utf-8"))
            if args.fuel_audit
            else None
        )
        vrc = runs[args.vrc]
        anchor = runs[args.anchor]
        nocollab = runs[args.nocollab]
        result = {
            "mode": args.mode,
            "seeds": sorted(seeds),
            "vrc": args.vrc,
            "anchor": args.anchor,
            "nocollab": args.nocollab,
            "main_h1": evaluate_main_h1(
                [per_seed_metric(vrc[s]) for s in seeds],
                [per_seed_metric(anchor[s]) for s in seeds],
            ),
            "nocollab_h1": evaluate_nocollab_h1(
                [per_seed_metric(vrc[s]) for s in seeds],
                [per_seed_metric(nocollab[s]) for s in seeds],
            ),
            "secondary_gates": evaluate_secondary_gates(
                vrc, anchor, fuel_audit=fuel
            ),
            "safety": evaluate_safety_gate(vrc, anchor),
        }
        result["overall"] = overall_verdict(
            h1=result["main_h1"],
            nocollab=result["nocollab_h1"],
            secondary=result["secondary_gates"],
            safety=result["safety"],
            m0_status="pass",
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("overall:", result["overall"]["status"])
        return 0

    if args.command == "dev-rehearsal":
        seeds = _parse_seeds(args.seeds)
        _guard_dev_seeds(seeds)
        if sorted(seeds) != sorted(DEV_SEEDS):
            raise SystemExit(
                "REFUSED: dev-rehearsal requires exactly DEV_SEEDS "
                f"(got {sorted(seeds)})"
            )
        wiring = json.loads(args.wiring_audit.read_text(encoding="utf-8"))
        fuel = json.loads(args.fuel_audit.read_text(encoding="utf-8"))
        selected = json.loads(args.selected_anchor.read_text(encoding="utf-8"))
        anchor_id = selected["selected"]
        methods = list(ANCHOR_METHODS) + ["vrc_full", "vrc_nocollab"]
        runs, problems = load_runs(args.runs_dir, methods=methods, seeds=seeds)
        if problems:
            print("run problems:", *problems, sep="\n")
            return 1
        m0 = audit_m0(
            runs_dir=args.runs_dir,
            wiring=wiring,
            fuel_audit=fuel,
            methods=methods,
            seeds=seeds,
        )
        vrc = runs["vrc_full"]
        anchor = runs[anchor_id]
        nocollab = runs["vrc_nocollab"]
        h1 = evaluate_main_h1(
            [per_seed_metric(vrc[s]) for s in seeds],
            [per_seed_metric(anchor[s]) for s in seeds],
        )
        nc_h1 = evaluate_nocollab_h1(
            [per_seed_metric(vrc[s]) for s in seeds],
            [per_seed_metric(nocollab[s]) for s in seeds],
        )
        secondary = evaluate_secondary_gates(vrc, anchor, fuel_audit=fuel)
        safety = evaluate_safety_gate(vrc, anchor)
        overall = overall_verdict(
            h1=h1,
            nocollab=nc_h1,
            secondary=secondary,
            safety=safety,
            m0_status=m0["status"],
        )
        verdict = rehearsal_verdict(
            m0=m0,
            h1=h1,
            nocollab=nc_h1,
            secondary=secondary,
            safety=safety,
        )
        report = {
            "rehearsal_verdict": verdict["rehearsal_verdict"],
            "verdict_reasons": verdict["reasons"],
            "m0": m0,
            "selected_anchor": selected,
            "main_h1": h1,
            "nocollab_h1": nc_h1,
            "secondary_gates": secondary,
            "safety": safety,
            "overall": overall,
            "methods": methods,
            "seeds": sorted(seeds),
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = args.output_dir / "dev_rehearsal_report.json"
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        md_path = args.output_dir / "dev_rehearsal_report.md"
        md_path.write_text(_report_markdown(report), encoding="utf-8")
        print("rehearsal_verdict:", report["rehearsal_verdict"])
        return 0 if report["rehearsal_verdict"] == "READY_FOR_FINAL" else 1

    if args.command == "build-manifest":
        selected = json.loads(args.selected_anchor.read_text(encoding="utf-8"))
        rehearsal = json.loads(args.rehearsal_report.read_text(encoding="utf-8"))
        m0 = json.loads(args.m0_audit.read_text(encoding="utf-8"))
        fuel = json.loads(args.fuel_audit.read_text(encoding="utf-8"))
        wiring = json.loads(args.wiring_audit.read_text(encoding="utf-8"))
        manifest = build_manifest(
            selected_anchor=selected,
            rehearsal=rehearsal,
            m0=m0,
            fuel_audit=fuel,
            wiring=wiring,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print("manifest written to", args.output)
        return 0

    if args.command == "validate-manifest":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        result = validate_manifest(manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["valid"] else 1

    parser.error(f"unhandled command {args.command!r}")
    return 2


def _report_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# VRC 开发集彩排报告（66501-66508）",
        "",
        f"- **rehearsal_verdict**: `{report['rehearsal_verdict']}`",
        f"- **overall**: `{report['overall']['status']}`",
        "",
        "## M0 审计",
        f"- status: `{report['m0']['status']}`",
        "- checks: "
        + ", ".join(
            f"{key}={value}" for key, value in report["m0"]["checks"].items()
        ),
        "",
        "## 锚点",
        f"- selected: `{report['selected_anchor']['selected']}` "
        f"(pooled M={report['selected_anchor']['pooled_m']:.3f})",
        "",
        "## 主 H1（VRC vs anchor）",
        f"- status: `{report['main_h1']['status']}`; wins "
        f"{report['main_h1']['wins']}/{report['main_h1']['valid_pairs']}; "
        f"p={report['main_h1']['p_value']:.4g}; median rel improvement="
        f"{report['main_h1']['median_relative_improvement']}",
        "",
        "## NoCollab H1",
        f"- status: `{report['nocollab_h1']['status']}`; mean diff="
        f"{report['nocollab_h1']['mean_difference_vrc_minus_nocollab']}",
        "",
        "## 二级门禁",
    ]
    for name, gate in report["secondary_gates"].items():
        lines.append(
            f"- `{name}`: **{gate['status']}** (ucb95="
            f"{gate.get('ucb95')}, lcb95={gate.get('lcb95')}, bound="
            f"{gate.get('bound')})"
        )
    lines.append("")
    lines.append("## 安全门禁")
    safety = report["safety"]
    lines.append(
        f"- `emergency_braking`: **{safety['status']}** tier="
        f"{safety.get('tier')} anchor_rate="
        f"{safety.get('anchor_rate_per_1000')}"
    )
    lines.append("")
    lines.append(
        "> 本报告为开发集彩排，不构成最终验收结论；最终集 77501-77510 "
        "尚未运行。"
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
