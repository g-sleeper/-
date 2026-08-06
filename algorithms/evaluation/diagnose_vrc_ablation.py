"""Ablation diagnosis for VRC Step B-v2 (D-2026-08-07 protocol step 4b).

Combines traffic raw JSONs (pooled/per-seed M = all_waiting_total_s /
departed_count, frozen preregistration definition) with probe npz logs
(argmax flips vs NoCollab, Top-K churn from stored rollout collaborators,
message age/delay, candidate-set stats) across ablation arms:

  * real   -- frozen real V2X (pen 0.6, lat 100+/-50ms, drop 5%, TTL 10s)
  * ideal  -- same model/checkpoint, ideal delivery (same interface)
  * shuffle-- real delivery but message content deterministically permuted
              inside each agent's candidate set (same marginal messages)

Reads probe npz pairs (full / nocollab) and raw evaluation JSONs and writes
a versioned JSON + MD report.  Stored ``collaborators`` key is optional: when
absent (pre-persistence real v4 logs) Top-K ids are recomputed offline with
the same deterministic Plackett-Luce argmax as vrc_gate_report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


def load_probe(probe_dir: Path, seed: int) -> dict:
    p = probe_dir / f"probe_log_{seed}.npz"
    if not p.is_file():
        raise FileNotFoundError(p)
    d = np.load(p)
    return {k: d[k] for k in d.files}


def compute_topk_churn(collaborators: np.ndarray) -> float:
    """Mean 1 - |S_t ∩ S_{t+1}| / |S_t| over agents and consecutive moments.

    Consecutive pairs whose previous set is empty are skipped (cold start is
    not churn).  Returns 0.0 when there is no evidence.
    """
    time_steps, agents, _ = collaborators.shape
    churns: List[float] = []
    for agent in range(agents):
        previous: Optional[set] = None
        for step in range(time_steps):
            current = {
                int(value) for value in collaborators[step, agent] if value != -1
            }
            if previous is not None and previous:
                churns.append(1.0 - len(previous & current) / len(previous))
            previous = current
    return float(np.mean(churns)) if churns else 0.0


def _masked_categorical(logits: torch.Tensor, valid_counts: torch.Tensor) -> torch.Tensor:
    """Categorical probs with invalid actions masked (matches controller)."""
    action_dim = int(logits.shape[-1])
    valid = (
        torch.arange(action_dim, device=logits.device).reshape(1, 1, -1)
        < valid_counts.unsqueeze(-1)
    )
    masked = logits.masked_fill(~valid, -1e8)
    return torch.softmax(masked, dim=-1)


@torch.no_grad()
def recompute_collaborators(
    model,
    observations: torch.Tensor,
    candidate_mask: torch.Tensor,
    message_features: torch.Tensor,
    message_age: torch.Tensor,
    message_delay: torch.Tensor,
) -> torch.Tensor:
    """Deterministic Top-K ids from the frozen model (vrc_gate_report path)."""
    encoded = model.encode(observations)
    logits = model.vrc_collaboration_logits(
        encoded, message_features, message_age, message_delay, candidate_mask
    )
    collaborators, _, _ = model.select_collaborators(
        logits, deterministic=True, candidate_mask=candidate_mask
    )
    return collaborators


def probe_stats(
    full: Mapping[str, np.ndarray],
    nocollab: Mapping[str, np.ndarray],
    model=None,
    label: str = "arm",
) -> dict:
    assert np.allclose(full["simulation_time"], nocollab["simulation_time"]), label
    T = int(full["actions"].shape[0])
    agents = int(full["actions"].shape[1])
    flips = full["actions"] != nocollab["actions"]
    cm = full["candidate_mask"]
    age = full["message_age"][cm]
    delay = full["message_delay"][cm]
    zero_candidate_steps = int((cm.sum(axis=-1) == 0).sum())

    if "collaborators" in full:
        collabs = np.asarray(full["collaborators"], dtype=np.int64)
        stored = True
    else:
        if model is None:
            raise ValueError(f"{label} probe has no collaborators and no model given")
        collabs = recompute_collaborators(
            model,
            torch.from_numpy(np.asarray(full["observations"], dtype=np.float32)),
            torch.from_numpy(cm),
            torch.from_numpy(np.asarray(full["message_features"], dtype=np.float32)),
            torch.from_numpy(np.asarray(full["message_age"], dtype=np.float32)),
            torch.from_numpy(np.asarray(full["message_delay"], dtype=np.float32)),
        ).numpy()
        stored = False
    selected = collabs != -1
    selected_rows = selected.any(axis=-1)
    valid_rows = np.asarray(full["valid_counts"]) > 0
    return {
        "label": label,
        "decision_steps": T,
        "total_agent_decisions": int(T * agents),
        "argmax_flips_vs_nocollab": int(flips.sum()),
        "argmax_flip_rate_vs_nocollab": float(flips.mean()),
        "collaborators_source": "stored" if stored else "recomputed",
        "topk_churn": compute_topk_churn(collabs),
        "selected_row_fraction": (
            float(selected_rows[valid_rows].mean()) if valid_rows.any() else 0.0
        ),
        "selection_nonlocal": (
            float(
                ((collabs != np.arange(agents).reshape(1, agents, 1)) & selected).sum()
                / selected.sum()
            )
            if bool(selected.any())
            else 0.0
        ),
        "age_mean": float(age.mean()) if len(age) else None,
        "age_near_ttl_frac": float((age > 0.9).mean()) if len(age) else None,
        "delay_mean_s": float(delay.mean()) if len(delay) else None,
        "delay_max_s": float(delay.max()) if len(delay) else None,
        "candidate_counts_mean": float(cm.sum(axis=-1).mean()),
        "zero_candidate_agent_steps": zero_candidate_steps,
        "zero_candidate_frac": float(zero_candidate_steps / (T * agents)) if T else None,
    }


def load_raw_runs(path: Path) -> Dict[int, dict]:
    rows = json.loads(path.read_text())
    if isinstance(rows, dict) and "runs" in rows:
        rows = rows["runs"]
    by_seed: Dict[int, dict] = {}
    for row in rows:
        if row.get("status") != "complete":
            continue
        merged = dict(row)
        official = row.get("official_metrics")
        if isinstance(official, Mapping):
            merged.update(official)
        seed = int(row["seed"])
        by_seed[seed] = merged
    return by_seed


def pooled_m(runs: Mapping[int, dict]) -> Optional[float]:
    if not runs:
        return None
    return sum(float(r["all_waiting_total_s"]) for r in runs.values()) / sum(
        float(r["departed_count"]) for r in runs.values()
    )


def per_seed_m(runs: Mapping[int, dict]) -> Dict[int, float]:
    return {
        seed: float(r["all_waiting_total_s"]) / float(r["departed_count"])
        for seed, r in sorted(runs.items())
    }


def traffic_stats(
    runs: Mapping[int, dict],
    anchor_runs: Optional[Mapping[int, dict]] = None,
    nocollab_runs: Optional[Mapping[int, dict]] = None,
) -> dict:
    stats = {
        "pooled_m": pooled_m(runs),
        "per_seed_m": per_seed_m(runs),
        "n_seeds": len(runs),
        "arrived_total": sum(float(r["arrived"]) for r in runs.values()),
        "remaining_total": sum(float(r["remaining"]) for r in runs.values()),
    }
    if anchor_runs:
        paired = sorted(set(runs) & set(anchor_runs))
        wins = sum(
            1
            for seed in paired
            if per_seed_m(runs)[seed] < per_seed_m(anchor_runs)[seed]
        )
        stats["vs_anchor"] = {
            "pooled_m_ratio": (
                pooled_m(runs) / pooled_m(anchor_runs)
                if pooled_m(anchor_runs)
                else None
            ),
            "per_seed_wins": wins,
            "per_seed_losses": len(paired) - wins,
            "paired_seeds": paired,
        }
    if nocollab_runs:
        paired = sorted(set(runs) & set(nocollab_runs))
        wins = sum(
            1
            for seed in paired
            if per_seed_m(runs)[seed] < per_seed_m(nocollab_runs)[seed]
        )
        stats["vs_nocollab"] = {
            "pooled_m_ratio": (
                pooled_m(runs) / pooled_m(nocollab_runs)
                if pooled_m(nocollab_runs)
                else None
            ),
            "per_seed_wins": wins,
            "per_seed_losses": len(paired) - wins,
            "paired_seeds": paired,
        }
    return stats


def action_divergence(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> float:
    assert np.allclose(a["simulation_time"], b["simulation_time"])
    return float((a["actions"] != b["actions"]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", nargs="+", action="append", metavar="LABEL=PATH")
    ap.add_argument("--raw", nargs="+", action="append", metavar="LABEL=PATH")
    ap.add_argument("--nocollab-probe-dir", type=Path)
    ap.add_argument("--nocollab-raw", type=Path)
    ap.add_argument("--anchor-raw", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[66501, 66502, 66503, 66504, 66505, 66506, 66507, 66508])
    ap.add_argument("--ttl", type=float, default=10.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    seeds = list(args.seeds)
    pairs: List[Tuple[str, Path]] = []
    for group in args.probe_dir or []:
        for item in group:
            label, path = item.split("=", 1)
            pairs.append((label, Path(path)))
    raws: List[Tuple[str, Path]] = []
    for group in args.raw or []:
        for item in group:
            label, path = item.split("=", 1)
            raws.append((label, Path(path)))

    model = None
    if args.checkpoint is not None:
        from algorithms.coslight.vrc_gate_report import load_checkpoint_model

        model, _ = load_checkpoint_model(args.checkpoint)

    nocollab_probe = {
        seed: load_probe(args.nocollab_probe_dir, seed) for seed in seeds
    }
    anchor_runs = load_raw_runs(args.anchor_raw) if args.anchor_raw else None
    nocollab_runs = load_raw_runs(args.nocollab_raw) if args.nocollab_raw else None

    report = {
        "schema": "vrc_ablation_diagnosis_v1",
        "frozen_context": {
            "seeds": seeds,
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "vrc_ttl_s": args.ttl,
        },
        "probe_arms": {},
        "traffic_arms": {},
        "cross_arm": {},
    }

    for label, path in pairs:
        arm_probe = {}
        for seed in seeds:
            full = load_probe(path, seed)
            arm_probe[seed] = probe_stats(full, nocollab_probe[seed], model=model, label=label)
        pooled = {k: float(np.mean([arm_probe[s][k] for s in seeds]))
                  for k in ("argmax_flip_rate_vs_nocollab", "topk_churn",
                            "age_mean", "age_near_ttl_frac", "delay_mean_s",
                            "selected_row_fraction", "candidate_counts_mean",
                            "zero_candidate_frac") if arm_probe[seeds[0]][k] is not None}
        report["probe_arms"][label] = {"pooled": pooled, "per_seed": arm_probe}

    for label, path in raws:
        runs = load_raw_runs(path)
        report["traffic_arms"][label] = traffic_stats(runs, anchor_runs, nocollab_runs)

    # cross-arm action divergence (same seeds, same checkpoint)
    arm_labels = [label for label, _ in pairs]
    if len(arm_labels) >= 2:
        report["cross_arm"]["action_divergence"] = {}
        for i, (la, pa) in enumerate(pairs):
            for lb, pb in pairs[i + 1:]:
                divs = []
                for seed in seeds:
                    divs.append(action_divergence(
                        load_probe(pa, seed), load_probe(pb, seed)))
                report["cross_arm"]["action_divergence"][f"{la}_vs_{lb}"] = {
                    "mean": float(np.mean(divs)),
                    "per_seed": dict(zip(seeds, divs)),
                }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
