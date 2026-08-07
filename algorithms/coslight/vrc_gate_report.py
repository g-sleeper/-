"""Step A structural gate report for CoSLight VRC (spec §5 / plan Task 1.3).

Offline, pure-function tool: loads one CoSLight checkpoint (V18 VRC format)
plus Task 1.2 probe npz logs (``probe_log_<seed>.npz``) and recomputes the
six structural gates plus diagnostics without SUMO.

Frozen probe-log schema (Task 1.2, 11 keys; ``collaborators`` is
backward-compatible -- older npz logs without it fall back to offline
recomputation):
    simulation_time   [T]
    observations      [T, a, OBS_DIM]
    valid_counts      [T, a]
    action_masks      [T, a, na] bool
    phase_features    [T, a, na, PHASE_FEATURES]
    candidate_mask    [T, a, a] bool
    message_features  [T, a, a, MSG_FEATURE_DIM]
    message_age       [T, a, a]
    message_delay     [T, a, a]
    actions           [T, a]
    collaborators     [T, a, top_k] (optional; stored rollout Top-K ids)

Offline recomputation (per seed, per decision moment, valid rows only):
  * Full:       real candidate_mask, pressure_prior_scale = checkpoint value
  * NoCollab:   all-False candidate_mask, same scale (default); when
                ``--nocollab-probe-log`` is given, the NoCollab candidate /
                message tensors come from the separate no-collab rollout npz
  * local-only: all-False candidate_mask, pressure_prior_scale = 0
  Derived:
    z^collab   = Full - NoCollab          (exact zero under NoCollab)
    z^pressure = NoCollab - local-only    (scaled pressure-prior term only)
    collab_logits_magnitude_ratio = mean|z^collab| / mean|z^pressure|

Gates (spec §5, all aggregated over the development set):
    1. argmax_flip(Full, NoCollab)     in [0.05, 0.90]
    2. illegal_action_rate             == 0
    3. selection_nonlocal              > 0.05
    4. selection_self                  < 0.95
    5. probe_topk_churn                > 0
    6. mean_kl(pi_Full || pi_NoCollab) in [0.001, 1.0]

Semantics / interpretation (frozen for Task 1.3):
  * argmax / argmax_flip use the *masked* action distribution (deterministic
    argmax of ``_masked_categorical`` probs), matching the rollout action
    semantics and ``_probe_policy``.
  * illegal_action_rate uses the *raw* Full logits argmax (before the valid
    action mask / valid_counts) and counts the fraction of valid rows whose
    argmax falls outside ``action_masks`` -- this keeps the "action-mask
    regression" gate non-vacuous.
  * Top-K selections: when the npz stores ``collaborators`` (rollout-time
    selections), the report uses them verbatim; otherwise it recomputes them
    offline with ``select_collaborators(deterministic=True,
    candidate_mask=...)`` on the VRC collaboration logits.
  * selection_nonlocal = fraction of selected slots that are not the agent
    itself; selection_self = fraction that are the agent itself.  The VRC
    candidate set excludes the diagonal (``i not in C_i(t)``), so
    selection_self is structurally 0 and selection_nonlocal is 1 for any
    non-empty selection; gates 3/4 are structural sanity checks.
  * probe_topk_churn = mean over agents of
    1 - |S_t ∩ S_{t+1}| / |S_t| over consecutive decision moments with a
    non-empty previous Top-K set (never bridges across seeds).

Checkpoint loading mirrors ``controller._load_checkpoint``'s format-version
semantics but does not require a SUMO scenario payload: model dimensions and
the neighbor mask are taken from the checkpoint itself, so this tool is fully
offline (deviation from "initialize(payload) then _load_checkpoint", which
needs the SUMO-built scenario metadata; see task report).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.coslight.controller import (
    compute_collaborator_gate_aux,  # noqa: E402
    CHECKPOINT_FORMAT_VERSION,
    CoSLightNetwork,
    DEFAULT_TOP_K,
    HOLD_PRIOR_BIAS,
    MSG_FEATURE_DIM,
    NEW_VRC_PARAMS,
    PHASE_FEATURES,
    PRESSURE_PRIOR_SCALE,
    _masked_categorical,
)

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
        "collaborators",
    }
)

GATE_NAMES = (
    "argmax_flip",
    "illegal_action_rate",
    "selection_nonlocal",
    "selection_self",
    "probe_topk_churn",
    "mean_kl",
)

GATE_SPECS: Dict[str, str] = {
    "argmax_flip": "[0.05, 0.90]",
    "illegal_action_rate": "= 0",
    "selection_nonlocal": "> 0.05",
    "selection_self": "< 0.95",
    "probe_topk_churn": "> 0",
    "mean_kl": "[0.001, 1.0]",
}

# lower/upper bounds with strictness flags (spec §5 table).
GATE_RULES: Dict[str, Dict[str, Optional[float] | bool]] = {
    "argmax_flip": {"lower": 0.05, "upper": 0.90, "lower_strict": False, "upper_strict": False},
    "illegal_action_rate": {"lower": 0.0, "upper": 0.0, "lower_strict": False, "upper_strict": False},
    "selection_nonlocal": {"lower": 0.05, "upper": None, "lower_strict": True, "upper_strict": False},
    "selection_self": {"lower": None, "upper": 0.95, "lower_strict": False, "upper_strict": True},
    "probe_topk_churn": {"lower": 0.0, "upper": None, "lower_strict": True, "upper_strict": False},
    "mean_kl": {"lower": 0.001, "upper": 1.0, "lower_strict": False, "upper_strict": False},
}


def _gate_pass(name: str, value: float) -> bool:
    rule = GATE_RULES[name]
    lower = rule["lower"]
    upper = rule["upper"]
    if lower is not None:
        ok = value > lower if rule["lower_strict"] else value >= lower
        if not ok:
            return False
    if upper is not None:
        ok = value < upper if rule["upper_strict"] else value <= upper
        if not ok:
            return False
    return True


def load_checkpoint_model(
    path: str | Path, top_k: Optional[int] = None
) -> Tuple[CoSLightNetwork, dict]:
    """Load a CoSLight checkpoint into a network without a SUMO payload.

    Mirrors ``controller._load_checkpoint``'s format-version semantics for the
    collaboration flags and pressure-prior scale, then loads weights with the
    same tolerance for the VRC/V17 parameter set.  Dimensions and the neighbor
    mask come from the checkpoint itself (``model_config`` / ``neighbor_mask``),
    which is what makes the tool fully offline.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("CoSLight checkpoint must contain model_state_dict")
    format_version = int(checkpoint.get("format_version", 0))
    if format_version > CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "CoSLight checkpoint format is newer than this runtime: "
            f"checkpoint={format_version}, runtime={CHECKPOINT_FORMAT_VERSION}"
        )
    model_config = checkpoint.get("model_config")
    if not isinstance(model_config, dict):
        raise ValueError("CoSLight checkpoint is missing model_config")
    required_config = ("num_agents", "obs_dim", "act_dim", "top_k", "hidden")
    if any(key not in model_config for key in required_config):
        raise ValueError(
            f"CoSLight checkpoint model_config is missing keys; expected "
            f"{required_config}, got {sorted(model_config)}"
        )
    requested_top_k = int(top_k) if top_k is not None else int(model_config["top_k"])
    if requested_top_k != int(model_config["top_k"]):
        raise ValueError(
            f"--top-k {requested_top_k} does not match checkpoint model_config "
            f"top_k {int(model_config['top_k'])}"
        )
    model = CoSLightNetwork(
        num_agents=int(model_config["num_agents"]),
        obs_dim=int(model_config["obs_dim"]),
        act_dim=int(model_config["act_dim"]),
        top_k=requested_top_k,
        hidden=int(model_config["hidden"]),
        neighbor_mask=checkpoint.get("neighbor_mask"),
    )
    # Same format-version toggles as controller._load_checkpoint.
    model.use_legacy_collaboration = format_version < 10
    model.use_learned_topk_collaboration = format_version >= 17
    model.use_vrc_collaboration = format_version >= 18
    model.use_pressure_prior = format_version >= 11
    model.use_local_actor_encoder = format_version >= 14
    if model.use_pressure_prior:
        training_config = checkpoint.get("training_config") or {}
        model.pressure_prior_scale = float(
            training_config.get("pressure_prior_scale", PRESSURE_PRIOR_SCALE)
        )
        model.hold_prior_bias = float(
            training_config.get("hold_prior_bias", HOLD_PRIOR_BIAS)
        )
    model.use_collab_gate = (
        str(model_config.get("collab_gate", "off")).lower() == "on"
    )
    incompatible = model.load_state_dict(
        checkpoint["model_state_dict"], strict=False
    )
    unexpected = set(incompatible.unexpected_keys)
    missing = set(incompatible.missing_keys) - set(NEW_VRC_PARAMS)
    if unexpected or missing:
        raise ValueError(
            "CoSLight checkpoint model parameters are incompatible: "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    model.eval()
    return model, checkpoint


def load_probe_npz(path: str | Path) -> dict:
    """Load one Task 1.2 probe npz into a plain dict of numpy arrays."""
    with np.load(path) as data:
        return {key: np.array(data[key]) for key in data.files}


def discover_probe_logs(directory: str | Path) -> List[Tuple[str, Path]]:
    """Return sorted (seed, path) pairs for ``probe_log_<seed>.npz`` files."""
    entries: List[Tuple[str, Path]] = []
    for path in sorted(Path(directory).glob("probe_log_*.npz")):
        entries.append((path.stem[len("probe_log_"):], path))
    return entries


def _validate_probe_data(
    model: CoSLightNetwork, data: Mapping[str, np.ndarray], label: str
) -> None:
    missing = PROBE_KEYS - {"collaborators"} - set(data)
    if missing:
        raise ValueError(f"{label} is missing keys: {sorted(missing)}")
    time_steps = int(np.asarray(data["simulation_time"]).shape[0])
    agents = int(model.num_agents)
    expected = {
        "observations": (time_steps, agents, int(model.obs_dim)),
        "valid_counts": (time_steps, agents),
        "action_masks": (time_steps, agents, int(model.act_dim)),
        "phase_features": (time_steps, agents, int(model.act_dim), PHASE_FEATURES),
        "candidate_mask": (time_steps, agents, agents),
        "message_features": (time_steps, agents, agents, MSG_FEATURE_DIM),
        "message_age": (time_steps, agents, agents),
        "message_delay": (time_steps, agents, agents),
        "actions": (time_steps, agents),
        "collaborators": (time_steps, agents, int(model.top_k)),
    }
    for key, shape in expected.items():
        if key == "collaborators" and key not in data:
            continue
        actual = tuple(np.asarray(data[key]).shape)
        if actual != shape:
            raise ValueError(
                f"{label} {key} shape mismatch: expected {shape}, got {actual}"
            )
    if bool((np.asarray(data["valid_counts"]) < 1).any()):
        raise ValueError(f"{label} contains rows with no valid action")
    candidate_mask = np.asarray(data["candidate_mask"], dtype=bool)
    diagonal = np.eye(agents, dtype=bool)
    if bool((candidate_mask & diagonal).any()):
        raise ValueError(
            f"{label} candidate_mask includes the self diagonal "
            "(frozen VRC semantics: i not in C_i(t))"
        )


def _probe_tensors(
    model: CoSLightNetwork, data: Mapping[str, np.ndarray]
) -> Dict[str, torch.Tensor | np.ndarray]:
    _validate_probe_data(model, data, "probe log")
    return {
        "simulation_time": np.asarray(data["simulation_time"]),
        "observations": torch.from_numpy(
            np.asarray(data["observations"], dtype=np.float32)
        ),
        "valid_counts": torch.from_numpy(
            np.asarray(data["valid_counts"], dtype=np.int64)
        ),
        "action_masks": torch.from_numpy(
            np.asarray(data["action_masks"], dtype=bool)
        ),
        "phase_features": torch.from_numpy(
            np.asarray(data["phase_features"], dtype=np.float32)
        ),
        "candidate_mask": torch.from_numpy(
            np.asarray(data["candidate_mask"], dtype=bool)
        ),
        "message_features": torch.from_numpy(
            np.asarray(data["message_features"], dtype=np.float32)
        ),
        "message_age": torch.from_numpy(
            np.asarray(data["message_age"], dtype=np.float32)
        ),
        "message_delay": torch.from_numpy(
            np.asarray(data["message_delay"], dtype=np.float32)
        ),
        "recorded_actions": torch.from_numpy(
            np.asarray(data["actions"], dtype=np.int64)
        ),
        "stored_collaborators": (
            torch.from_numpy(
                np.asarray(data["collaborators"], dtype=np.int64)
            )
            if "collaborators" in data
            else None
        ),
    }


@torch.no_grad()
def recompute_logits(
    model: CoSLightNetwork,
    observations: torch.Tensor,
    phase_features: torch.Tensor,
    candidate_mask: torch.Tensor,
    message_features: torch.Tensor,
    message_age: torch.Tensor,
    message_delay: torch.Tensor,
    pressure_prior_scale: float,
    valid_counts: Optional[torch.Tensor] = None,
    action_masks: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Recompute VRC action logits + deterministic Top-K selections.

    Mirrors ``controller.act``'s VRC branch (``deterministic=True``) without
    the critic/values computation: encode -> vrc_collaboration_logits ->
    select_collaborators -> selected_collaborator_context -> _actor_logits.
    ``pressure_prior_scale`` is applied temporarily and restored afterwards.
    """
    previous_scale = float(model.pressure_prior_scale)
    try:
        model.pressure_prior_scale = float(pressure_prior_scale)
        encoded = model.encode(observations)
        collaboration_logits = model.vrc_collaboration_logits(
            encoded, message_features, message_age, message_delay, candidate_mask
        )
        collaborators, _, _ = model.select_collaborators(
            collaboration_logits,
            deterministic=True,
            candidate_mask=candidate_mask,
        )
        collaborator_context = model.selected_collaborator_context(
            encoded, collaborators, message_features, message_age, message_delay
        )
        gate_aux = compute_collaborator_gate_aux(
            collaborators, message_age, message_delay, candidate_mask,
            model.num_agents,
        )
        action_logits = model._actor_logits(
            encoded,
            collaborators,
            phase_features,
            collaborator_context=collaborator_context,
            collaborator_gate_aux=gate_aux,
            valid_action_counts=valid_counts,
            action_masks=action_masks,
        )
    finally:
        model.pressure_prior_scale = previous_scale
    return {
        "action_logits": action_logits,
        "collaborators": collaborators,
        "collaboration_logits": collaboration_logits,
    }


def compute_topk_churn(collaborators: torch.Tensor) -> float:
    """Mean 1 - |S_t ∩ S_{t+1}| / |S_t| over agents and consecutive moments.

    Consecutive pairs whose previous set is empty are skipped (cold start is
    not churn).  Returns 0.0 when there is no evidence (no consecutive pairs
    with a non-empty previous Top-K set).
    """
    array = collaborators.detach().cpu().numpy()
    time_steps, agents, _ = array.shape
    churns: List[float] = []
    for agent in range(agents):
        previous: Optional[set] = None
        for step in range(time_steps):
            current = {
                int(value) for value in array[step, agent] if value != -1
            }
            if previous is not None and previous:
                churns.append(1.0 - len(previous & current) / len(previous))
            previous = current
    return float(np.mean(churns)) if churns else 0.0


def compute_gate_metrics(
    *,
    full_logits: torch.Tensor,
    nocollab_logits: torch.Tensor,
    local_logits: torch.Tensor,
    valid_counts: torch.Tensor,
    action_masks: torch.Tensor,
    collaborators: torch.Tensor,
) -> dict:
    """Compute all six gates + diagnostics from recomputed logits.

    All inputs are batched over decision moments: logits [T, a, na],
    valid_counts [T, a], action_masks [T, a, na] bool, collaborators
    [T, a, top_k].  Only rows with ``valid_counts > 0`` enter the means.
    """
    if full_logits.ndim != 3:
        raise ValueError("expected [T, a, na] action logits")
    valid = valid_counts > 0
    full_dist = _masked_categorical(full_logits, valid_counts, action_masks)
    nocollab_dist = _masked_categorical(
        nocollab_logits, valid_counts, action_masks
    )
    full_argmax = torch.argmax(full_dist.probs, dim=-1)
    nocollab_argmax = torch.argmax(nocollab_dist.probs, dim=-1)
    argmax_flip = float((full_argmax != nocollab_argmax)[valid].float().mean())

    # Raw Full argmax before the valid action mask: the "action-mask
    # regression" gate is non-vacuous only when the mask is applied here.
    raw_full_argmax = torch.argmax(full_logits, dim=-1)
    legal = (raw_full_argmax < valid_counts) & torch.gather(
        action_masks.to(torch.bool), -1, raw_full_argmax.unsqueeze(-1)
    ).squeeze(-1)
    illegal_action_rate = float((~legal)[valid].float().mean())

    # Manual KL (the installed torch's Categorical predates kl_divergence).
    # Masked invalid entries have zero probability, so the eps-clamped logs
    # keep 0 * log(0) well-defined.
    p = full_dist.probs
    q = nocollab_dist.probs
    eps = 1e-12
    mean_kl = float(
        (p * (torch.log(p + eps) - torch.log(q + eps))).sum(dim=-1)[valid].mean()
    )

    z_collab = full_logits - nocollab_logits
    z_pressure = nocollab_logits - local_logits
    collab_mag = float(z_collab.abs()[valid].mean())
    pressure_mag = float(z_pressure.abs()[valid].mean())
    collab_logits_magnitude_ratio = (
        collab_mag / pressure_mag if pressure_mag > 0.0 else None
    )

    agents = int(full_logits.shape[1])
    selected = collaborators != -1
    total_selected = int(selected.sum())
    agent_index = torch.arange(
        agents, device=collaborators.device
    ).reshape(1, agents, 1)
    self_count = int(((collaborators == agent_index) & selected).sum())
    nonlocal_count = int(((collaborators != agent_index) & selected).sum())
    if total_selected > 0:
        selection_self = self_count / total_selected
        selection_nonlocal = nonlocal_count / total_selected
    else:
        selection_self = 0.0
        selection_nonlocal = 0.0
    probe_topk_churn = compute_topk_churn(collaborators)

    # Diagnostic top-1 / top-2 margin over the valid actions of the Full
    # distribution (raw logits with invalid entries masked).
    action_dim = int(full_logits.shape[-1])
    valid_action = (
        torch.arange(action_dim, device=full_logits.device)
        .reshape(1, 1, -1)
        < valid_counts.unsqueeze(-1)
    ) & action_masks.to(torch.bool)
    valid_logits = full_logits.masked_fill(~valid_action, -1e8)
    top2 = torch.topk(valid_logits, k=2, dim=-1).values
    top1_top2_margin = float((top2[..., 0] - top2[..., 1])[valid].mean())

    return {
        "argmax_flip": argmax_flip,
        "illegal_action_rate": illegal_action_rate,
        "selection_nonlocal": selection_nonlocal,
        "selection_self": selection_self,
        "probe_topk_churn": probe_topk_churn,
        "mean_kl": mean_kl,
        "collab_logits_magnitude_ratio": collab_logits_magnitude_ratio,
        "top1_top2_margin": top1_top2_margin,
        "collab_logits_mean_abs": collab_mag,
        "pressure_logits_mean_abs": pressure_mag,
    }


@torch.no_grad()
def compute_seed_artifacts(
    model: CoSLightNetwork,
    data: Mapping[str, np.ndarray],
    *,
    nocollab_data: Optional[Mapping[str, np.ndarray]] = None,
    pressure_scales: Optional[Sequence[float]] = None,
) -> dict:
    """Recompute VRC logits/selections for one seed at the requested scales.

    Returns a dict with the probe tensors and ``variants`` keyed by the
    pressure-prior scale (checkpoint scale is always included).
    """
    tensors = _probe_tensors(model, data)
    base_scale = float(model.pressure_prior_scale)
    scales: List[float] = []
    for scale in [base_scale, *(float(s) for s in (pressure_scales or []))]:
        if scale not in scales:
            scales.append(scale)
    empty_mask = torch.zeros_like(tensors["candidate_mask"])
    local = recompute_logits(
        model,
        tensors["observations"],
        tensors["phase_features"],
        empty_mask,
        tensors["message_features"],
        tensors["message_age"],
        tensors["message_delay"],
        pressure_prior_scale=0.0,
        valid_counts=tensors["valid_counts"],
        action_masks=tensors["action_masks"],
    )
    nocollab_tensors = (
        _probe_tensors(model, nocollab_data) if nocollab_data is not None else None
    )
    variants: Dict[float, Dict[str, torch.Tensor]] = {}
    for scale in scales:
        if nocollab_tensors is not None:
            nocollab = recompute_logits(
                model,
                tensors["observations"],
                tensors["phase_features"],
                nocollab_tensors["candidate_mask"],
                nocollab_tensors["message_features"],
                nocollab_tensors["message_age"],
                nocollab_tensors["message_delay"],
                pressure_prior_scale=scale,
                valid_counts=tensors["valid_counts"],
                action_masks=tensors["action_masks"],
            )
        else:
            nocollab = recompute_logits(
                model,
                tensors["observations"],
                tensors["phase_features"],
                empty_mask,
                tensors["message_features"],
                tensors["message_age"],
                tensors["message_delay"],
                pressure_prior_scale=scale,
                valid_counts=tensors["valid_counts"],
                action_masks=tensors["action_masks"],
            )
        full = recompute_logits(
            model,
            tensors["observations"],
            tensors["phase_features"],
            tensors["candidate_mask"],
            tensors["message_features"],
            tensors["message_age"],
            tensors["message_delay"],
            pressure_prior_scale=scale,
            valid_counts=tensors["valid_counts"],
            action_masks=tensors["action_masks"],
        )
        full_collaborators = tensors.get("stored_collaborators")
        if full_collaborators is None:
            full_collaborators = full["collaborators"]
        variants[scale] = {
            "full_logits": full["action_logits"],
            "nocollab_logits": nocollab["action_logits"],
            "local_logits": local["action_logits"],
            "collaborators": full_collaborators,
        }
    return {
        "simulation_time": tensors["simulation_time"],
        "valid_counts": tensors["valid_counts"],
        "action_masks": tensors["action_masks"],
        "candidate_mask": tensors["candidate_mask"],
        "recorded_actions": tensors["recorded_actions"],
        "variants": variants,
    }


def _seed_diagnostics(artifacts: dict, base_scale: float) -> dict:
    valid_counts = artifacts["valid_counts"]
    valid = valid_counts > 0
    valid_count = int(valid.sum())
    candidate_mask = artifacts["candidate_mask"]
    cardinality = candidate_mask.sum(dim=-1)
    full_logits = artifacts["variants"][base_scale]["full_logits"]
    full_dist = _masked_categorical(
        full_logits, valid_counts, artifacts["action_masks"]
    )
    recomputed_argmax = torch.argmax(full_dist.probs, dim=-1)
    recorded_match = float(
        (recomputed_argmax == artifacts["recorded_actions"])[valid]
        .float()
        .mean()
    )
    collaborators = artifacts["variants"][base_scale]["collaborators"]
    selected_rows = (collaborators != -1).any(dim=-1)
    return {
        "probe_topk_churn": compute_topk_churn(collaborators),
        "decision_moments": int(full_logits.shape[0]),
        "valid_rows": valid_count,
        "candidate_cardinality": (
            {
                "min": float(cardinality[valid].min()),
                "mean": float(cardinality[valid].float().mean()),
                "max": float(cardinality[valid].max()),
            }
            if valid_count
            else {"min": 0.0, "mean": 0.0, "max": 0.0}
        ),
        "nonempty_candidate_row_fraction": (
            float((cardinality > 0)[valid].float().mean()) if valid_count else 0.0
        ),
        "selected_row_fraction": (
            float(selected_rows[valid].float().mean()) if valid_count else 0.0
        ),
        "recorded_actions_match_recomputed_argmax": recorded_match,
    }


def _gate_entry(name: str, value: float) -> dict:
    return {
        "value": value,
        "spec": GATE_SPECS[name],
        "pass": _gate_pass(name, value),
    }


def _pooled_churn(artifacts: Sequence[Tuple[str, dict]], scale: float) -> float:
    """Mean per-seed Top-K churn (never bridges across seeds)."""
    churns = [
        compute_topk_churn(art["variants"][scale]["collaborators"])
        for _, art in artifacts
    ]
    return float(np.mean(churns)) if churns else 0.0


def build_report(
    model: CoSLightNetwork,
    probe_dir: str | Path,
    *,
    nocollab_probe_dir: Optional[str | Path] = None,
    alphas: Optional[Sequence[float]] = None,
    checkpoint_path: Optional[str | Path] = None,
    checkpoint: Optional[dict] = None,
) -> dict:
    """Run the full Step A gate report over all probe logs."""
    if not model.use_vrc_collaboration:
        raise ValueError(
            "vrc_gate_report requires a V18 checkpoint "
            "(use_vrc_collaboration=True)"
        )
    seeds = discover_probe_logs(probe_dir)
    if not seeds:
        raise FileNotFoundError(
            f"no probe_log_<seed>.npz files found in {probe_dir}"
        )
    nocollab_seeds: Dict[str, Path] = {}
    if nocollab_probe_dir is not None:
        nocollab_seeds = dict(discover_probe_logs(nocollab_probe_dir))
    base_scale = float(model.pressure_prior_scale)
    scales: List[float] = []
    for scale in [base_scale, *(float(a) for a in (alphas or []))]:
        if scale not in scales:
            scales.append(scale)

    artifacts: List[Tuple[str, dict]] = []
    per_seed: Dict[str, dict] = {}
    for seed, path in seeds:
        data = load_probe_npz(path)
        nocollab_data = None
        if nocollab_probe_dir is not None:
            if seed not in nocollab_seeds:
                raise FileNotFoundError(
                    f"nocollab probe log for seed {seed} not found in "
                    f"{nocollab_probe_dir}"
                )
            nocollab_data = load_probe_npz(nocollab_seeds[seed])
        seed_artifacts = compute_seed_artifacts(
            model,
            data,
            nocollab_data=nocollab_data,
            pressure_scales=scales,
        )
        artifacts.append((seed, seed_artifacts))
        per_seed[str(seed)] = _seed_diagnostics(seed_artifacts, base_scale)

    def _concat(key: str) -> torch.Tensor:
        return torch.cat(
            [art["variants"][base_scale][key] for _, art in artifacts], dim=0
        )

    metrics = compute_gate_metrics(
        full_logits=_concat("full_logits"),
        nocollab_logits=_concat("nocollab_logits"),
        local_logits=_concat("local_logits"),
        valid_counts=torch.cat([art["valid_counts"] for _, art in artifacts], dim=0),
        action_masks=torch.cat([art["action_masks"] for _, art in artifacts], dim=0),
        collaborators=_concat("collaborators"),
    )
    # probe_topk_churn is pooled per seed: concatenated collaborators would
    # bridge across seeds at the boundary, violating the metric's semantics.
    metrics = {
        **metrics,
        "probe_topk_churn": _pooled_churn(artifacts, base_scale),
    }
    gates = {name: _gate_entry(name, metrics[name]) for name in GATE_NAMES}
    step_a_pass = all(entry["pass"] for entry in gates.values())

    alpha_scan: List[dict] = []
    for scale in scales:
        scale_metrics = compute_gate_metrics(
            full_logits=torch.cat(
                [art["variants"][scale]["full_logits"] for _, art in artifacts],
                dim=0,
            ),
            nocollab_logits=torch.cat(
                [art["variants"][scale]["nocollab_logits"] for _, art in artifacts],
                dim=0,
            ),
            local_logits=torch.cat(
                [art["variants"][scale]["local_logits"] for _, art in artifacts],
                dim=0,
            ),
            valid_counts=torch.cat(
                [art["valid_counts"] for _, art in artifacts], dim=0
            ),
            action_masks=torch.cat(
                [art["action_masks"] for _, art in artifacts], dim=0
            ),
            collaborators=torch.cat(
                [art["variants"][scale]["collaborators"] for _, art in artifacts],
                dim=0,
            ),
        )
        scale_metrics = {
            **scale_metrics,
            "probe_topk_churn": _pooled_churn(artifacts, scale),
        }
        alpha_scan.append(
            {
                "alpha": scale,
                **{
                    name: scale_metrics[name]
                    for name in (*GATE_NAMES, "collab_logits_magnitude_ratio", "top1_top2_margin")
                },
                "gates_pass": all(
                    _gate_pass(name, scale_metrics[name]) for name in GATE_NAMES
                ),
            }
        )

    checkpoint_info = checkpoint if isinstance(checkpoint, dict) else {}
    return {
        "checkpoint": str(checkpoint_path) if checkpoint_path is not None else None,
        "checkpoint_format_version": int(checkpoint_info.get("format_version", 0)),
        "top_k": int(model.top_k),
        "pressure_prior_scale": base_scale,
        "probe_log_dir": str(probe_dir),
        "nocollab_probe_log_dir": (
            str(nocollab_probe_dir) if nocollab_probe_dir is not None else None
        ),
        "seeds": [seed for seed, _ in artifacts],
        "num_seeds": len(artifacts),
        "gates": gates,
        "diagnostics": {
            "collab_logits_magnitude_ratio": metrics["collab_logits_magnitude_ratio"],
            "top1_top2_margin": metrics["top1_top2_margin"],
            "collab_logits_mean_abs": metrics["collab_logits_mean_abs"],
            "pressure_logits_mean_abs": metrics["pressure_logits_mean_abs"],
        },
        "per_seed": per_seed,
        "alpha_scan": alpha_scan,
        "step_a_pass": step_a_pass,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Step A structural gate report for CoSLight VRC (spec §5): "
            "recompute Full/NoCollab/local-only logits from Task 1.2 probe "
            "logs and evaluate the six structural gates offline."
        )
    )
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="V18 CoSLight checkpoint (.pt)"
    )
    parser.add_argument(
        "--probe-log", type=Path, required=True,
        help="directory with one probe_log_<seed>.npz per development seed",
    )
    parser.add_argument(
        "--nocollab-probe-log", type=Path, default=None,
        help="optional directory with no-collab rollout probe npz files "
        "(otherwise NoCollab is recomputed with an all-False mask in the same npz)",
    )
    parser.add_argument(
        "--alphas", type=float, nargs="*", default=None,
        help="pressure-prior scales for the diagnostic alpha scan "
        "(default: checkpoint scale only; checkpoint scale is always included)",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("report.json"), help="output JSON path"
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K,
        help="top-k must match the checkpoint model_config (default 5)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    model, checkpoint = load_checkpoint_model(args.checkpoint, top_k=args.top_k)
    report = build_report(
        model,
        args.probe_log,
        nocollab_probe_dir=args.nocollab_probe_log,
        alphas=args.alphas,
        checkpoint_path=args.checkpoint,
        checkpoint=checkpoint,
    )
    output = Path(args.output)
    if output.parent != Path("."):
        output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary = {
        "checkpoint": report["checkpoint"],
        "pressure_prior_scale": report["pressure_prior_scale"],
        "num_seeds": report["num_seeds"],
        "gates": {
            name: {"value": entry["value"], "pass": entry["pass"]}
            for name, entry in report["gates"].items()
        },
        "step_a_pass": report["step_a_pass"],
        "output": str(output),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
