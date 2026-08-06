"""Collector for Task E: convert per-entry-point raw eval JSON -> unified runs.

Each evaluation entry point emits a slightly different raw envelope:

- maxpressure_benchmark.evaluate:  ``{"runs": [row with method/seed/status]}``
- mappo.evaluate_checkpoint:       ``{"runs": [row with seed/status]}``
- ippo.evaluate_ckpt:              ``{"details": [row with seed/state]}``

This helper injects the frozen method label, maps ``state`` -> ``status``,
reuses the preregistration row_to_unified/normalize/is_valid pipeline, and
writes one unified ``<method>_seed<seed>.json`` per valid run.  Non-complete
runs are skipped; INVALID runs are reported and never written.  Final seeds
(77501-77510) are hard-refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from algorithms.evaluation.preregistration_vrc import (
    FINAL_SEEDS,
    _parse_seeds,
    row_to_unified,
)
from algorithms.evaluation.unified_schema import is_valid, normalize


def _extract_rows(data: Any) -> List[Mapping[str, Any]]:
    """Return per-run rows regardless of entry-point envelope."""
    if isinstance(data, Mapping):
        for key in ("runs", "details"):
            rows = data.get(key)
            if isinstance(rows, list):
                return [r for r in rows if isinstance(r, Mapping)]
        return [data]
    if isinstance(data, list):
        return [r for r in data if isinstance(r, Mapping)]
    return []


def _row_status(row: Mapping[str, Any]) -> str:
    status = row.get("status")
    if status is not None:
        return str(status)
    state = row.get("state")
    if state is not None:
        return "complete" if str(state).upper() == "COMPLETED" else str(state)
    return "unknown"


def collect_one_file(
    input_path: Path,
    method: str,
    out_dir: Path,
    *,
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """Convert one raw file into per-seed unified run JSONs.

    Returns a per-file summary; raises SystemExit(REFUSED_FINAL_SEED) when a
    requested seed lies in the frozen final set.
    """
    final_hit = sorted(set(seeds) & FINAL_SEEDS)
    if final_hit:
        raise SystemExit("REFUSED_FINAL_SEED")

    data = json.loads(input_path.read_text(encoding="utf-8"))
    summary: Dict[str, Any] = {
        "input": str(input_path),
        "method": method,
        "valid": 0,
        "invalid": 0,
        "skipped": 0,
        "files": [],
        "invalid_reasons": [],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in _extract_rows(data):
        if _row_status(row) != "complete":
            summary["skipped"] += 1
            continue
        seed = row.get("seed")
        if seed is None:
            summary["invalid"] += 1
            summary["invalid_reasons"].append(f"{input_path.name}: missing seed")
            continue
        enriched = dict(row)
        enriched["method"] = method
        enriched.setdefault("status", "complete")
        try:
            unified = row_to_unified(enriched)
        except KeyError as exc:  # missing method/seed etc.
            summary["invalid"] += 1
            summary["invalid_reasons"].append(f"{input_path.name}: {exc}")
            continue
        norm = normalize(unified)
        if not is_valid(norm):
            summary["invalid"] += 1
            summary["invalid_reasons"].append(
                f"{method}_seed{seed}: " + "; ".join(norm["invalid_reasons"])
            )
            continue
        out_path = out_dir / f"{method}_seed{seed}.json"
        out_path.write_text(
            json.dumps(norm, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        summary["valid"] += 1
        summary["files"].append(out_path.name)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True,
                        help="raw eval JSON (repeatable)")
    parser.add_argument("--method", action="append", required=True,
                        help="frozen method label, aligned with --input")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", default="66501-66508",
                        help="comma/range list of allowed seeds")
    args = parser.parse_args(argv)

    if len(args.input) != len(args.method):
        parser.error("--input and --method must appear the same number of times")

    seeds = _parse_seeds(args.seeds)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    total = {"valid": 0, "invalid": 0, "skipped": 0}
    problems: list[str] = []
    for input_path, method in zip(args.input, args.method):
        summary = collect_one_file(
            Path(input_path), method, args.out_dir, seeds=seeds
        )
        for key in ("valid", "invalid", "skipped"):
            total[key] += summary[key]
        problems.extend(summary["invalid_reasons"])
        print(
            f"[collect] {Path(input_path).name}: valid={summary['valid']} "
            f"invalid={summary['invalid']} skipped={summary['skipped']}"
        )
    print(
        f"[collect] TOTAL valid={total['valid']} invalid={total['invalid']} "
        f"skipped={total['skipped']}"
    )
    if problems:
        print("[collect] INVALID reasons:")
        for reason in problems:
            print(f"  - {reason}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
