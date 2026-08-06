"""Offline α scan for the VRC pressure-prior scale (scheme 3, spec §4).

Reads Task 1.3 probe-log npz files (one fixed rollout: the same observations
and collaboration outputs) plus a checkpoint, then recomputes, for every
candidate α, the frozen metric set by mutating the runtime attribute
``CoSLightNetwork.pressure_prior_scale = α`` before each forward pass:

  1. argmax_flip(Full, NoCollab)          - fraction of (decision, agent)
     rows where the deterministic masked argmax flips between the Full
     collaboration path and NoCollab (empty candidate set).
  2. mean_kl(π_Full ‖ π_NoCollab)         - mean row-wise KL divergence of the
     masked action distributions.
  3. collab_logits_magnitude_ratio        - mean|z^collab| / mean|z^pressure|
     with z^collab = Full - NoCollab and z^pressure = NoCollab - local-only
     (α=0, empty mask), restricted to valid rows; diagnostic only.
  4. top1_top2_margin                     - mean (top1 - top2) of the Full
     logits over valid action slots; diagnostic only.
  5. illegal_action_rate                  - fraction of argmax actions outside
     the action mask; must be 0.
  6. selection_nonlocal / selection_self / probe_topk_churn - offline Top-K
     selection metrics over the VRC candidate set (same semantics as Task 1.3
     / ``_probe_policy``; nonlocal = not self and not a direct neighbor from
     the checkpoint neighbor mask; churn = 1 - |A∩B|/|A∪B| of the selected
     sets between consecutive decisions within a seed).
  7. prior_flip_rate(α)                   - argmax flip between
     local + α·pressure (NoCollab at α) and local (α=0, empty mask).

Selection rule (frozen, spec §4): the largest α that passes the structural
gate (spec §5, six items) and has prior_flip_rate(α) ≥ 0.05; if α=1.0 passes
it wins.  K=5 is preregistered frozen - this script only records the
recommendation.

The script never runs SUMO or training: the checkpoint is loaded through the
controller's existing ``_load_checkpoint`` path (offline model constructed
from checkpoint metadata) and the stored rollout tensors are replayed through
``CoSLightNetwork.act`` (deterministic argmax, masked distribution).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from . import controller
except ImportError:  # pragma: no cover - direct script invocation
    from algorithms.coslight import controller

logger = logging.getLogger(__name__)

# Frozen probe-log schema (Task 1.2 / Task 1.3): one npz per seed with these
# exact keys; the arrays are [T, ...] with T the number of joint decisions.
PROBE_KEYS = (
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
)
DEFAULT_ALPHAS = (1.0, 0.5, 0.3, 0.1)
PRIOR_FLIP_MIN = 0.05  # spec §4: the prior must remain observable after降权.
DEFAULT_TOP_K = 5

# Frozen structural gate (spec §5).  strict comparisons follow the spec text
# (selection_nonlocal > 0.05, selection_self < 0.95, probe_topk_churn > 0).
GATE_RULES: Dict[str, Dict[str, Optional[float]]] = {
    "argmax_flip": {"lo": 0.05, "hi": 0.90},
    "mean_kl": {"lo": 0.001, "hi": 1.0},
    "illegal_action_rate": {"lo": 0.0, "hi": 0.0},
    "selection_nonlocal": {"lo": 0.05, "hi": None, "strict_lo": True},
    "selection_self": {"lo": None, "hi": 0.95, "strict_hi": True},
    "probe_topk_churn": {"lo": 0.0, "hi": None, "strict_lo": True},
}
GATE_REQUIREMENTS: Dict[str, str] = {
    "argmax_flip": "[0.05, 0.90]",
    "mean_kl": "[0.001, 1.0]",
    "illegal_action_rate": "= 0",
    "selection_nonlocal": "> 0.05",
    "selection_self": "< 0.95",
    "probe_topk_churn": "> 0",
}


# ---------------------------------------------------------------------------
# Checkpoint loading (reuses controller._load_checkpoint; no SUMO/training).
# ---------------------------------------------------------------------------
def load_checkpoint_model(path: str | Path) -> Tuple[Any, Dict[str, Any]]:
    """Build an offline eval-mode CoSLightNetwork from a checkpoint.

    The controller's ``_load_checkpoint`` performs all format/semantic/weight
    validation and restores the VRC flags and the stored ``pressure_prior_scale``.
    Only the controller module globals it reads (``_model``, ``_tls_order``,
    ``_phase_orders``, ``_state_builder``, ``_value_normalizer``) are set up
    from the checkpoint metadata itself.
    """
    checkpoint = controller.load_checkpoint_metadata(path)
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("checkpoint is missing model_config")
    neighbor_mask = checkpoint.get("neighbor_mask")
    if neighbor_mask is None:
        raise ValueError(
            "checkpoint is missing neighbor_mask (requires a V18 checkpoint)"
        )
    model = controller.CoSLightNetwork(
        num_agents=int(model_config["num_agents"]),
        obs_dim=int(model_config["obs_dim"]),
        act_dim=int(model_config["act_dim"]),
        top_k=int(model_config["top_k"]),
        hidden=int(model_config.get("hidden", controller.TRANS_HIDDEN)),
        neighbor_mask=neighbor_mask,
    )
    controller._model = model
    controller._tls_order = [str(tid) for tid in checkpoint["tls_order"]]
    controller._phase_orders = {
        str(tid): [int(phase) for phase in phases]
        for tid, phases in checkpoint.get("phase_orders", {}).items()
    }
    # _load_checkpoint only assigns the restored phase-feature schema here.
    controller._state_builder = SimpleNamespace(phase_feature_schema=None)
    controller._value_normalizer = controller.RunningValueNorm()
    controller._load_checkpoint(path, load_optimizer=False)
    model.eval()
    return model, checkpoint


# ---------------------------------------------------------------------------
# Probe-log loading.
# ---------------------------------------------------------------------------
def load_probe_records(
    probe_log_dir: str | Path,
) -> Tuple[List[Path], List[List[Dict[str, np.ndarray]]]]:
    """Load every seed's probe npz into per-seed, time-sorted record lists."""
    probe_log_dir = Path(probe_log_dir)
    files = sorted(probe_log_dir.glob("probe_log_*.npz"))
    if not files:
        files = sorted(probe_log_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(
            f"no probe npz files found under {probe_log_dir}"
        )
    records_by_seed: List[List[Dict[str, np.ndarray]]] = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in PROBE_KEYS if key not in data.files]
            if missing:
                raise ValueError(
                    f"{path} is missing probe keys: {missing}"
                )
            arrays = {key: np.asarray(data[key]) for key in PROBE_KEYS}
        records = _records_from_arrays(arrays)
        if records:
            records_by_seed.append(records)
        else:
            logger.warning("probe file %s has no decisions; skipped", path)
    if not records_by_seed:
        raise ValueError(f"no probe records found under {probe_log_dir}")
    return files, records_by_seed


def _records_from_arrays(
    arrays: Mapping[str, np.ndarray],
) -> List[Dict[str, np.ndarray]]:
    times = np.asarray(arrays["simulation_time"])
    if times.ndim != 1 or times.size == 0:
        return []
    order = np.argsort(times)
    return [
        {key: arrays[key][index] for key in PROBE_KEYS}
        for index in order
    ]


# ---------------------------------------------------------------------------
# Forward helpers (fixed rollout tensors through the model).
# ---------------------------------------------------------------------------
def _record_tensors(record: Mapping[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    def arr(key: str, dtype: Any) -> torch.Tensor:
        return torch.from_numpy(np.asarray(record[key], dtype=dtype))

    return {
        "observations": arr("observations", np.float32).unsqueeze(0),
        "valid_counts": arr("valid_counts", np.int64),
        "action_masks": arr("action_masks", bool),
        "phase_features": arr("phase_features", np.float32).unsqueeze(0),
        "candidate_mask": arr("candidate_mask", bool).unsqueeze(0),
        "message_features": arr("message_features", np.float32).unsqueeze(0),
        "message_age": arr("message_age", np.float32).unsqueeze(0),
        "message_delay": arr("message_delay", np.float32).unsqueeze(0),
    }


def _validate_record(record: Mapping[str, np.ndarray], model: Any) -> None:
    agents = int(model.num_agents)
    expected = {
        "observations": (agents, int(model.obs_dim)),
        "valid_counts": (agents,),
        "action_masks": (agents, int(model.act_dim)),
        "phase_features": (agents, int(model.act_dim), controller.PHASE_FEATURES),
        "candidate_mask": (agents, agents),
        "message_features": (agents, agents, controller.MSG_FEATURE_DIM),
        "message_age": (agents, agents),
        "message_delay": (agents, agents),
        "actions": (agents,),
    }
    for key, shape in expected.items():
        actual = np.asarray(record[key]).shape
        if actual != shape:
            raise ValueError(
                f"probe record key {key!r} has shape {actual}, expected {shape}"
            )


def _act_logits(
    model: Any,
    tensors: Mapping[str, torch.Tensor],
    alpha: float,
    full: bool,
) -> Any:
    """Deterministic ``act`` at the given pressure_prior_scale.

    ``full=True`` passes the stored VRC candidate tensors; ``full=False``
    passes no candidate tensors (``candidate_mask=None``), which the model
    treats as C_i(t)=∅ - the exact-zero NoCollab / local-only branch.
    """
    model.pressure_prior_scale = float(alpha)
    kwargs = {}
    if full:
        kwargs = {
            "candidate_mask": tensors["candidate_mask"],
            "message_features": tensors["message_features"],
            "message_age": tensors["message_age"],
            "message_delay": tensors["message_delay"],
        }
    with torch.no_grad():
        return model.act(
            tensors["observations"],
            tensors["valid_counts"],
            deterministic=True,
            action_masks=tensors["action_masks"],
            phase_features=tensors["phase_features"],
            **kwargs,
        )


def _probs_and_argmax(
    model: Any,
    logits: torch.Tensor,
    tensors: Mapping[str, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    distribution = controller._masked_categorical(
        logits, tensors["valid_counts"], tensors["action_masks"]
    )
    probs = distribution.probs.detach().cpu()
    return probs, torch.argmax(probs, dim=-1)


def _kl_rowwise(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (p * (torch.log(p + eps) - torch.log(q + eps))).sum(dim=-1)


def _top1_top2_margin(
    logits: torch.Tensor,
    valid_counts: torch.Tensor,
    action_masks: torch.Tensor,
) -> Tuple[float, int]:
    """Mean (top1 - top2) of the Full logits over valid action slots."""
    logits = logits[0]
    act_dim = int(logits.shape[-1])
    counts = torch.as_tensor(
        valid_counts, dtype=torch.long, device=logits.device
    )
    valid = (
        torch.arange(act_dim, device=logits.device)[None, :] < counts[:, None]
    ) & torch.as_tensor(action_masks, dtype=torch.bool, device=logits.device)
    usable = valid.sum(dim=-1) >= 2
    masked = logits.masked_fill(~valid, -1e8)
    top2 = torch.topk(masked, k=2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    return float(margin[usable].sum()), int(usable.sum())


def _selection_counts(
    collaborators: torch.Tensor, neighbor_mask: torch.Tensor
) -> Tuple[int, int, int]:
    """(self_count, nonlocal_count, selected_count) over non-padding slots."""
    selected = collaborators[0]  # [A, top_k], -1 = padding
    rows = torch.arange(selected.shape[0], device=selected.device).unsqueeze(1)
    valid = selected != -1
    picked = selected.clamp(min=0)
    is_self = valid & (picked == rows)
    is_nonlocal = valid & (picked != rows) & (
        ~neighbor_mask.to(device=selected.device)[rows, picked]
    )
    return int(is_self.sum()), int(is_nonlocal.sum()), int(valid.sum())


def _selection_churn(prev: torch.Tensor, curr: torch.Tensor) -> float:
    """Mean 1 - |A∩B|/|A∪B| of the selected sets between two decisions."""
    prev = prev[0].cpu().numpy()
    curr = curr[0].cpu().numpy()
    values = []
    for agent in range(prev.shape[0]):
        previous = {int(x) for x in prev[agent] if x != -1}
        current = {int(x) for x in curr[agent] if x != -1}
        if not previous and not current:
            values.append(0.0)
        elif not previous or not current:
            values.append(1.0)
        else:
            values.append(1.0 - len(previous & current) / len(previous | current))
    return float(np.mean(values)) if values else 0.0


def _evaluate_record(
    model: Any,
    tensors: Mapping[str, torch.Tensor],
    local_output: Any,
    alpha: float,
    neighbor_mask: torch.Tensor,
) -> Dict[str, Any]:
    """Per-decision metric contributions at one α (counts/sums over rows)."""
    full_output = _act_logits(model, tensors, alpha, full=True)
    nc_output = _act_logits(model, tensors, alpha, full=False)
    full_probs, full_argmax = _probs_and_argmax(
        model, full_output.action_logits, tensors
    )
    nc_probs, nc_argmax = _probs_and_argmax(
        model, nc_output.action_logits, tensors
    )
    _, local_argmax = _probs_and_argmax(
        model, local_output.action_logits, tensors
    )

    act_dim = int(full_output.action_logits.shape[-1])
    row_indices = torch.arange(int(model.num_agents))
    action_indices = torch.arange(act_dim)
    valid_rows = tensors["valid_counts"] > 0
    valid_actions = (
        action_indices[None, :] < tensors["valid_counts"][:, None]
    ) & tensors["action_masks"]

    flip = (full_argmax[0] != nc_argmax[0]) & valid_rows
    prior_flip = (nc_argmax[0] != local_argmax[0]) & valid_rows
    illegal = (~valid_actions[row_indices, full_argmax[0]]) & valid_rows
    kl_sum = float(_kl_rowwise(full_probs[0], nc_probs[0])[valid_rows].sum())

    z_collab = (full_output.action_logits[0] - nc_output.action_logits[0]).abs()
    z_pressure = (nc_output.action_logits[0] - local_output.action_logits[0]).abs()
    margin_sum, margin_count = _top1_top2_margin(
        full_output.action_logits, tensors["valid_counts"], tensors["action_masks"]
    )
    self_count, nonlocal_count, selected_count = _selection_counts(
        full_output.collaborators, neighbor_mask
    )

    return {
        "flip": int(flip.sum()),
        "kl_sum": kl_sum,
        "illegal": int(illegal.sum()),
        "prior_flip": int(prior_flip.sum()),
        "collab_abs": float(z_collab[valid_rows].sum()),
        "pressure_abs": float(z_pressure[valid_rows].sum()),
        "margin_sum": margin_sum,
        "margin_count": margin_count,
        "self_count": self_count,
        "nonlocal_count": nonlocal_count,
        "selected_count": selected_count,
        "row_count": int(valid_rows.sum()),
        "act_dim": act_dim,
        "full_collaborators": full_output.collaborators.detach().cpu(),
    }


# ---------------------------------------------------------------------------
# Gate and selection.
# ---------------------------------------------------------------------------
def _gate_judgment(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    items: Dict[str, Dict[str, Any]] = {}
    failures: List[str] = []
    for name, rule in GATE_RULES.items():
        value = float(metrics[name])
        lo = rule.get("lo")
        hi = rule.get("hi")
        ok = True
        if lo is not None:
            ok = ok and (value > lo if rule.get("strict_lo") else value >= lo)
        if hi is not None:
            ok = ok and (value < hi if rule.get("strict_hi") else value <= hi)
        items[name] = {
            "value": value,
            "ok": ok,
            "requirement": GATE_REQUIREMENTS[name],
        }
        if not ok:
            failures.append(name)
    return {
        "overall": "PASS" if not failures else "FAIL",
        "items": items,
        "failures": failures,
    }


def select_alpha(
    alpha_scan: Mapping[float, Dict[str, Any]],
    alphas: Sequence[float],
) -> Tuple[Optional[float], List[float]]:
    """Frozen rule: largest α passing the structural gate with prior flip ≥ 0.05."""
    candidates = [
        alpha
        for alpha in alphas
        if alpha_scan[alpha]["gate"]["overall"] == "PASS"
        and alpha_scan[alpha]["prior_flip_rate"] >= PRIOR_FLIP_MIN
    ]
    return (max(candidates) if candidates else None), candidates


# ---------------------------------------------------------------------------
# Scan.
# ---------------------------------------------------------------------------
def scan_alphas(
    model: Any,
    records_by_seed: Sequence[Sequence[Mapping[str, np.ndarray]]],
    alphas: Iterable[float],
    top_k: Optional[int] = None,
    neighbor_mask: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Recompute all frozen metrics on the fixed rollout for every α."""
    if neighbor_mask is None:
        neighbor_mask = model.neighbor_mask.detach().cpu()
    neighbor_mask = torch.as_tensor(neighbor_mask, dtype=torch.bool)
    if top_k is not None and int(top_k) != int(model.top_k):
        raise ValueError(
            f"top_k={top_k} does not match the checkpoint model top_k={model.top_k}"
        )
    top_k = int(model.top_k)
    alpha_list = _unique_floats(alphas)
    if not alpha_list:
        raise ValueError("at least one alpha is required")
    if not records_by_seed:
        raise ValueError("no probe records to scan")

    accumulators: Dict[float, Dict[str, float]] = {
        alpha: {
            "flip_sum": 0.0,
            "kl_sum": 0.0,
            "illegal_sum": 0.0,
            "prior_flip_sum": 0.0,
            "collab_abs_sum": 0.0,
            "pressure_abs_sum": 0.0,
            "slot_count": 0.0,
            "margin_sum": 0.0,
            "margin_count": 0.0,
            "self_count": 0.0,
            "nonlocal_count": 0.0,
            "selected_count": 0.0,
            "churn_sum": 0.0,
            "churn_count": 0.0,
            "row_count": 0.0,
            "decision_count": 0.0,
        }
        for alpha in alpha_list
    }

    for seed_records in records_by_seed:
        prepared = []
        for record in seed_records:
            _validate_record(record, model)
            tensors = _record_tensors(record)
            local_output = _act_logits(model, tensors, 0.0, full=False)
            prepared.append((tensors, local_output))
        if not prepared:
            continue
        record_selections: List[torch.Tensor] = []
        for tensors, local_output in prepared:
            for alpha in alpha_list:
                result = _evaluate_record(
                    model, tensors, local_output, alpha, neighbor_mask
                )
                accumulator = accumulators[alpha]
                accumulator["flip_sum"] += result["flip"]
                accumulator["kl_sum"] += result["kl_sum"]
                accumulator["illegal_sum"] += result["illegal"]
                accumulator["prior_flip_sum"] += result["prior_flip"]
                accumulator["collab_abs_sum"] += result["collab_abs"]
                accumulator["pressure_abs_sum"] += result["pressure_abs"]
                accumulator["slot_count"] += result["row_count"] * result["act_dim"]
                accumulator["margin_sum"] += result["margin_sum"]
                accumulator["margin_count"] += result["margin_count"]
                accumulator["self_count"] += result["self_count"]
                accumulator["nonlocal_count"] += result["nonlocal_count"]
                accumulator["selected_count"] += result["selected_count"]
                accumulator["row_count"] += result["row_count"]
                accumulator["decision_count"] += 1.0
            record_selections.append(result["full_collaborators"])
        for previous, current in zip(record_selections, record_selections[1:]):
            churn = _selection_churn(previous, current)
            for alpha in alpha_list:
                accumulators[alpha]["churn_sum"] += churn
                accumulators[alpha]["churn_count"] += 1.0

    alpha_scan: Dict[float, Dict[str, Any]] = {}
    for alpha in alpha_list:
        accumulator = accumulators[alpha]
        rows = accumulator["row_count"]
        if rows <= 0:
            raise ValueError("no valid rows in probe records")
        mean_abs_collab = accumulator["collab_abs_sum"] / accumulator["slot_count"]
        mean_abs_pressure = (
            accumulator["pressure_abs_sum"] / accumulator["slot_count"]
        )
        ratio = (
            mean_abs_collab / mean_abs_pressure
            if mean_abs_pressure > 0.0
            else None
        )
        metrics = {
            "argmax_flip": accumulator["flip_sum"] / rows,
            "mean_kl": accumulator["kl_sum"] / rows,
            "collab_logits_magnitude_ratio": ratio,
            "collab_logits_magnitude_ratio_components": {
                "mean_abs_collab": mean_abs_collab,
                "mean_abs_pressure": mean_abs_pressure,
            },
            "top1_top2_margin": (
                accumulator["margin_sum"] / accumulator["margin_count"]
                if accumulator["margin_count"] else 0.0
            ),
            "illegal_action_rate": accumulator["illegal_sum"] / rows,
            "selection_nonlocal": (
                accumulator["nonlocal_count"] / accumulator["selected_count"]
                if accumulator["selected_count"] else 0.0
            ),
            "selection_self": (
                accumulator["self_count"] / accumulator["selected_count"]
                if accumulator["selected_count"] else 0.0
            ),
            "probe_topk_churn": (
                accumulator["churn_sum"] / accumulator["churn_count"]
                if accumulator["churn_count"] else 0.0
            ),
            "prior_flip_rate": accumulator["prior_flip_sum"] / rows,
        }
        metrics["gate"] = _gate_judgment(metrics)
        alpha_scan[alpha] = metrics

    alpha_selected, candidates = select_alpha(alpha_scan, alpha_list)
    first = accumulators[alpha_list[0]]
    return {
        "alpha_scan": alpha_scan,
        "selection": {
            "candidates": candidates,
            "alpha_selected": alpha_selected,
        },
        "summary": {
            "agents": int(model.num_agents),
            "top_k": top_k,
            "decisions": int(first["decision_count"]),
            "rows": int(first["row_count"]),
        },
    }


def sanity_check(
    model: Any,
    records_by_seed: Sequence[Sequence[Mapping[str, np.ndarray]]],
    checkpoint_alpha: float,
) -> Dict[str, Any]:
    """Diagnostics comparing the offline recompute with stored rollout actions."""
    stored_bad = 0
    match = 0
    total_rows = 0
    act_dim = int(model.act_dim)
    agents = int(model.num_agents)
    for seed_records in records_by_seed:
        for record in seed_records:
            tensors = _record_tensors(record)
            output = _act_logits(model, tensors, checkpoint_alpha, full=True)
            _, argmax = _probs_and_argmax(model, output.action_logits, tensors)
            row_indices = torch.arange(agents)
            action_indices = torch.arange(act_dim)
            valid_actions = (
                action_indices[None, :] < tensors["valid_counts"][:, None]
            ) & tensors["action_masks"]
            stored = torch.as_tensor(
                np.asarray(record["actions"], dtype=np.int64)
            )
            out_of_range = (stored < 0) | (stored >= act_dim)
            stored_bad += int(
                (out_of_range | ~valid_actions[row_indices, stored.clamp(min=0)])
                .sum()
            )
            match += int((argmax[0] == stored).sum())
            total_rows += agents
    return {
        "checkpoint_alpha": float(checkpoint_alpha),
        "stored_actions_illegal_rate": (
            stored_bad / total_rows if total_rows else 0.0
        ),
        "offline_full_argmax_match_rate": (
            match / total_rows if total_rows else 0.0
        ),
        "note": (
            "offline_full_argmax_match_rate compares the offline deterministic "
            "argmax at the checkpoint alpha with the rollout's stored actions; "
            "a rate below 1 can be caused by the deterministic switch "
            "hysteresis applied after act() during the rollout, not by a "
            "tensor mismatch."
        ),
    }


# ---------------------------------------------------------------------------
# Report / CLI.
# ---------------------------------------------------------------------------
def _alpha_key(alpha: float) -> str:
    return f"{alpha:g}"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, (np.floating, np.integer)):
        return _json_safe(value.item())
    return value


def _unique_floats(values: Iterable[float]) -> List[float]:
    seen = set()
    result = []
    for value in values:
        item = float(value)
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _conclusion(selection: Mapping[str, Any]) -> Dict[str, Any]:
    selected = selection.get("alpha_selected")
    if selected is not None:
        return {
            "status": "PASS",
            "message": (
                f"alpha_selected={selected:g}: largest α passing the structural "
                "gate (spec §5) with prior_flip_rate ≥ 0.05; Step A alpha scan PASS."
            ),
        }
    return {
        "status": "FAIL",
        "message": (
            "no α passes the structural gate (spec §5) with prior_flip_rate ≥ 0.05; "
            "Step A gate FAIL - versioned re-open required (spec §4/§5), do not "
            "proceed to Step B."
        ),
    }


def build_report(
    *,
    checkpoint_path: str | Path,
    probe_log_dir: str | Path,
    probe_files: Sequence[Path],
    checkpoint: Mapping[str, Any],
    scan: Mapping[str, Any],
    top_k: int,
) -> Dict[str, Any]:
    checkpoint_alpha = float(
        checkpoint.get("training_config", {}).get(
            "pressure_prior_scale", controller.PRESSURE_PRIOR_SCALE
        )
    )
    return {
        "schema": "vrc_alpha_scan",
        "schema_version": 1,
        "checkpoint": str(checkpoint_path),
        "checkpoint_format_version": int(checkpoint.get("format_version", 0)),
        "checkpoint_alpha": checkpoint_alpha,
        "probe_log": str(probe_log_dir),
        "probe_files": [str(path) for path in probe_files],
        "top_k": int(top_k),
        "k_freeze_recommendation": {
            "K": int(top_k),
            "frozen": True,
            "note": (
                "K=5 is preregistered frozen (scheme 3 design); this script "
                "only records the recommendation."
            ),
        },
        "alphas": [_alpha_key(alpha) for alpha in scan["alpha_scan"]],
        "alpha_scan": {
            _alpha_key(alpha): row for alpha, row in scan["alpha_scan"].items()
        },
        "selection": {
            "rule": (
                "frozen (spec §4): largest α passing the structural gate "
                "(spec §5) with prior_flip_rate ≥ 0.05; α=1.0 wins if it passes."
            ),
            "candidates": [float(alpha) for alpha in scan["selection"]["candidates"]],
            "alpha_selected": scan["selection"]["alpha_selected"],
        },
        "conclusion": _conclusion(scan["selection"]),
        "summary": dict(scan["summary"]),
        "sanity": scan.get("sanity", {}),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Offline α scan for the VRC pressure-prior scale on a fixed "
            "rollout (scheme 3 spec §4). Reads a checkpoint and Task 1.3 "
            "probe-log npz files; never runs SUMO or training."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="V18 checkpoint path")
    parser.add_argument(
        "--probe-log",
        required=True,
        help="directory of Task 1.3 probe npz files (probe_log_<seed>.npz)",
    )
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=list(DEFAULT_ALPHAS),
        help="α scan set",
    )
    parser.add_argument(
        "--output",
        default="alpha_scan.json",
        help="output JSON path",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="frozen collaborator K (must match the checkpoint top_k)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    model, checkpoint = load_checkpoint_model(args.checkpoint)
    if int(args.top_k) != int(model.top_k):
        raise ValueError(
            f"--top-k {args.top_k} does not match checkpoint top_k {model.top_k}"
        )
    files, records_by_seed = load_probe_records(args.probe_log)
    alphas = _unique_floats(args.alphas)
    scan = scan_alphas(
        model,
        records_by_seed,
        alphas,
        top_k=args.top_k,
        neighbor_mask=model.neighbor_mask.cpu(),
    )
    checkpoint_alpha = float(
        checkpoint.get("training_config", {}).get(
            "pressure_prior_scale", controller.PRESSURE_PRIOR_SCALE
        )
    )
    scan["sanity"] = sanity_check(model, records_by_seed, checkpoint_alpha)
    model.pressure_prior_scale = checkpoint_alpha  # restore runtime attribute

    report = build_report(
        checkpoint_path=args.checkpoint,
        probe_log_dir=args.probe_log,
        probe_files=files,
        checkpoint=checkpoint,
        scan=scan,
        top_k=args.top_k,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(report), handle, ensure_ascii=False, indent=2)

    selected = report["selection"]["alpha_selected"]
    status = report["conclusion"]["status"]
    logger.info(
        "alpha scan written to %s (decisions=%s, alpha_selected=%s, status=%s)",
        output,
        report["summary"]["decisions"],
        selected,
        status,
    )
    print(
        f"alpha_selected={selected} status={status} "
        f"decisions={report['summary']['decisions']} output={output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
