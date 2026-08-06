"""Static wiring audit for the VRC M0 gate (Task 0 / P0-2).

For every evaluation method the audit reads the corresponding entry-point
source under ``algorithms/`` and reports whether the Protocol 2.0
high-frequency observer, the live collector, and the official-metrics path
are wired, plus the configured AI-frame interval.  It never runs a
simulation; it is the precondition gate before any M0 run.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]

OBSERVER_MODULE = "algorithms.evaluation.observer"
COLLECTOR_RUNTIME = "algorithms.evaluation.runtime"

METHOD_ENTRY_POINTS: Mapping[str, str] = {
    "fixed": "algorithms/maxpressure_benchmark/evaluate.py",
    "senior": "algorithms/maxpressure_benchmark/evaluate.py",
    "ippo_v8_ep160": "algorithms/ippo/evaluate_ckpt.py",
    "mappo_cooperative_ep160": "algorithms/mappo/evaluate_checkpoint.py",
    "vrc_full": "algorithms/coslight/evaluate.py",
    "vrc_nocollab": "algorithms/coslight/evaluate.py",
}

_FRAME_INTERVAL_RE = re.compile(
    r"ai_frame_interval_seconds\s*=\s*([0-9]+(?:\.[0-9]+)?)"
)
_CLI_DEFAULT_RE = re.compile(
    r'--ai-frame-interval["\']?\s*,\s*type=float,\s*default=([0-9.]+)'
)


def _source_text(repo_root: Path, entry_point: str) -> str:
    path = repo_root / entry_point
    if not path.exists():
        raise FileNotFoundError(f"entry point not found: {path}")
    return path.read_text(encoding="utf-8")


def _effective_interval(
    method: str, text: str
) -> tuple[float | None, str]:
    literals = [float(value) for value in _FRAME_INTERVAL_RE.findall(text)]
    if literals:
        # Entry points that set a literal always pass it straight into the
        # SimulationConfig (maxpressure/ippo/mappo).
        return literals[0], "literal"
    cli_defaults = [
        float(value) for value in _CLI_DEFAULT_RE.findall(text)
    ]
    if cli_defaults:
        return cli_defaults[0], "cli_default"
    return None, "unset"


def audit_method(repo_root: Path, method: str) -> Dict[str, Any]:
    """Return the wiring matrix row for one evaluation method."""
    if method not in METHOD_ENTRY_POINTS:
        raise KeyError(f"unknown method: {method}")
    entry_point = METHOD_ENTRY_POINTS[method]
    text = _source_text(repo_root, entry_point)
    observer_wired = OBSERVER_MODULE in text
    collector_wired = COLLECTOR_RUNTIME in text and "last_result" in text
    official_metrics_wired = (
        "official_metrics" in text
        and "to_dict" in text
        and "apply_tripinfo_completed_metrics" in text
    )
    observer_interval_s, interval_source = _effective_interval(method, text)
    end_frame_capable = observer_wired and collector_wired

    missing: list[str] = []
    if not observer_wired:
        missing.append("observer")
    if not collector_wired:
        missing.append("collector")
    if not official_metrics_wired:
        missing.append("official_metrics")
    if observer_interval_s is None or abs(observer_interval_s - 1.0) > 1e-9:
        missing.append("observer_interval_1s")
    status = "needs_fix" if missing else "ok"

    return {
        "method": method,
        "entry_point": entry_point,
        "observer_wired": observer_wired,
        "collector_wired": collector_wired,
        "official_metrics_wired": official_metrics_wired,
        "observer_interval_s": observer_interval_s,
        "interval_source": interval_source,
        "end_frame_capable": end_frame_capable,
        "status": status,
        "missing": missing,
    }


def audit_wiring(repo_root: Path) -> Dict[str, Any]:
    """Audit all six methods and return the full wiring matrix."""
    methods = {
        method: audit_method(repo_root, method)
        for method in METHOD_ENTRY_POINTS
    }
    return {
        "schema_version": 1,
        "repo_root": str(repo_root),
        "methods": methods,
        "summary": {
            "ok": sorted(
                method for method, row in methods.items()
                if row["status"] == "ok"
            ),
            "needs_fix": sorted(
                method for method, row in methods.items()
                if row["status"] == "needs_fix"
            ),
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "algorithms"
        / "evaluation"
        / "runs"
        / "vrc_m0_dev"
        / "wiring_audit.json",
    )
    args = parser.parse_args()
    result = audit_wiring(REPO_ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
