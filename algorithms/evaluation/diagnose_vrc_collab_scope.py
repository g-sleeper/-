"""Offline decomposition: phase-collab-scope local vs legacy on probe data.

D-2026-08-07-06 verification: with use_phase_collab_context=False, Full vs
NoCollab logit deltas must come ONLY from collab_bias -- i.e.
  delta_local == (collab_bias(ctx) - collab_bias(0)) * valid_rows
exactly (bit-identical local heads).  Also reports the legacy contamination
magnitude (phase-head leak) that the fix removes, and validates the offline
recomputation against the recorded rollout actions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from algorithms.coslight.controller import (
    compute_collaborator_gate_aux,
)
from algorithms.coslight.vrc_gate_report import (
    load_checkpoint_model,
    load_probe_npz,
    _probe_tensors,
)


@torch.no_grad()
def decompose(model, tensors: dict) -> dict:
    obs = tensors["observations"]
    pf = tensors["phase_features"]
    mf = tensors["message_features"]
    age = tensors["message_age"]
    delay = tensors["message_delay"]
    vc = tensors["valid_counts"]
    am = tensors["action_masks"]
    stored = tensors["stored_collaborators"]
    recorded = tensors["recorded_actions"]
    encoded = model.encode(obs)
    ctx = model.selected_collaborator_context(
        encoded, stored, mf, age, delay
    )
    ctx_zero = torch.zeros_like(ctx)
    valid_rows = (stored >= 0).any(dim=-1).unsqueeze(-1).to(ctx.dtype)
    bias_delta = (
        model.collab_bias(ctx) - model.collab_bias(ctx_zero)
    ) * valid_rows

    def logits(scope: bool, context: torch.Tensor, masked: bool) -> torch.Tensor:
        model.use_phase_collab_context = scope
        gate_aux = compute_collaborator_gate_aux(
            stored, tensors["message_age"], tensors["message_delay"],
            tensors["candidate_mask"], model.num_agents,
        )
        return model._actor_logits(
            encoded, stored, pf, collaborator_context=context,
            collaborator_gate_aux=gate_aux,
            valid_action_counts=vc if masked else None,
            action_masks=am if masked else None,
        )

    # Masking cancels in Full-NoCollab deltas (same mask both calls), so the
    # exact bias-only identity must be checked on unmasked logits.
    full_local = logits(False, ctx, False)
    none_local = logits(False, ctx_zero, False)
    full_legacy = logits(True, ctx, False)
    none_legacy = logits(True, ctx_zero, False)
    full_local_m = logits(False, ctx, True)
    none_local_m = logits(False, ctx_zero, True)
    full_legacy_m = logits(True, ctx, True)
    none_legacy_m = logits(True, ctx_zero, True)

    delta_local = full_local - none_local          # must equal bias_delta
    delta_legacy = full_legacy - none_legacy       # bias + legacy phase leak
    legacy_leak = delta_legacy - delta_local       # contamination removed

    flip_local = torch.argmax(full_local_m, dim=-1) != torch.argmax(none_local_m, dim=-1)
    flip_legacy = torch.argmax(full_legacy_m, dim=-1) != torch.argmax(none_legacy_m, dim=-1)
    recorded_match = (
        torch.argmax(full_legacy_m, dim=-1) == recorded
    ).float().mean()
    return {
        "bias_delta_absmean": float(bias_delta.abs().mean()),
        "bias_delta_absmax": float(bias_delta.abs().max()),
        "delta_local_absmean": float(delta_local.abs().mean()),
        "delta_local_eq_bias_allclose": bool(torch.allclose(delta_local, bias_delta, atol=1e-5, rtol=1e-5)),
        "delta_local_minus_bias_absmax": float(
            (delta_local - bias_delta).abs().max()
        ),
        "legacy_leak_absmean": float(legacy_leak.abs().mean()),
        "legacy_leak_absmax": float(legacy_leak.abs().max()),
        "flip_local_rate": float(flip_local.float().mean()),
        "flip_legacy_rate": float(flip_legacy.float().mean()),
        "flip_local_count": int(flip_local.sum()),
        "flip_legacy_count": int(flip_legacy.sum()),
        "recorded_match_rate_legacy": float(recorded_match),
        "agent_decisions": int(flip_local.numel()),
        "per_tls_flip_local": [
            int(flip_local[:, i].sum()) for i in range(flip_local.shape[1])
        ],
        "per_tls_flip_legacy": [
            int(flip_legacy[:, i].sum()) for i in range(flip_legacy.shape[1])
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--probe-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int,
                    default=list(range(66501, 66509)))
    args = ap.parse_args()

    model, _ = load_checkpoint_model(args.checkpoint)
    print("checkpoint scope default:",
          model.use_phase_collab_context, flush=True)

    per_seed = {}
    pooled = {
        "agent_decisions": 0,
        "bias_delta_absmean_sum": 0.0,
        "bias_delta_absmax": 0.0,
        "delta_local_eq_bias_allclose": True,
        "delta_local_minus_bias_absmax": 0.0,
        "legacy_leak_absmean_sum": 0.0,
        "legacy_leak_absmax": 0.0,
        "flip_local_count": 0,
        "flip_legacy_count": 0,
        "recorded_match_rate_legacy_sum": 0.0,
    }
    for seed in args.seeds:
        data = load_probe_npz(args.probe_dir / f"probe_log_{seed}.npz")
        tensors = _probe_tensors(model, data)
        stats = decompose(model, tensors)
        per_seed[str(seed)] = stats
        n = stats["agent_decisions"]
        pooled["agent_decisions"] += n
        pooled["bias_delta_absmean_sum"] += stats["bias_delta_absmean"] * n
        pooled["bias_delta_absmax"] = max(
            pooled["bias_delta_absmax"], stats["bias_delta_absmax"]
        )
        pooled["delta_local_eq_bias_allclose"] = (
            pooled["delta_local_eq_bias_allclose"]
            and stats["delta_local_eq_bias_allclose"]
        )
        pooled["delta_local_minus_bias_absmax"] = max(
            pooled["delta_local_minus_bias_absmax"],
            stats["delta_local_minus_bias_absmax"],
        )
        pooled["legacy_leak_absmean_sum"] += stats["legacy_leak_absmean"] * n
        pooled["legacy_leak_absmax"] = max(
            pooled["legacy_leak_absmax"], stats["legacy_leak_absmax"]
        )
        pooled["flip_local_count"] += stats["flip_local_count"]
        pooled["flip_legacy_count"] += stats["flip_legacy_count"]
        pooled["recorded_match_rate_legacy_sum"] += (
            stats["recorded_match_rate_legacy"] * n
        )

    pooled["bias_delta_absmean"] = (
        pooled["bias_delta_absmean_sum"] / pooled["agent_decisions"]
        if pooled["agent_decisions"] else None
    )
    pooled["legacy_leak_absmean"] = (
        pooled["legacy_leak_absmean_sum"] / pooled["agent_decisions"]
        if pooled["agent_decisions"] else None
    )
    pooled["flip_local_rate"] = (
        pooled["flip_local_count"] / pooled["agent_decisions"]
        if pooled["agent_decisions"] else None
    )
    pooled["flip_legacy_rate"] = (
        pooled["flip_legacy_count"] / pooled["agent_decisions"]
        if pooled["agent_decisions"] else None
    )
    pooled["recorded_match_rate_legacy"] = (
        pooled["recorded_match_rate_legacy_sum"] / pooled["agent_decisions"]
        if pooled["agent_decisions"] else None
    )
    report = {
        "schema": "vrc_collab_scope_offline_v2",
        "checkpoint": str(args.checkpoint),
        "checkpoint_scope_default": bool(model.use_phase_collab_context),
        "probe_dir": str(args.probe_dir),
        "seeds": list(args.seeds),
        "pooled": pooled,
        "per_seed": per_seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
