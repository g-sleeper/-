"""Unit tests for the VRC α scan (Task 1.4).

Fake 2-agent network + fixed tensors only: no SUMO, no real checkpoint.  The
crafted network makes every logit contribution deterministic:

- local-only logits = actor_head bias [0, 0.6]  → argmax action 1
- pressure prior    = α * phase_features[..., 5] with f5 = [0, -1]
- collab bias       = [0, +2] on Full rows via a deterministic
  msg_encoder → context_projection → collab_bias chain

so at α=1.0: NoCollab = [0, -0.4] → action 0 (prior flip vs local), while
Full = [0, 1.6] → action 1 (argmax flip vs NoCollab).  At α=0 the pressure
term vanishes, so prior_flip_rate(0)=0 and at small α the prior is too weak to
flip (NoCollab@0.1 = [0, 0.5] still picks action 1).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from algorithms.coslight import controller
from algorithms.coslight import vrc_alpha_scan as scan_mod


def _make_vrc_network():
    net = controller.CoSLightNetwork(
        num_agents=2,
        obs_dim=8,
        act_dim=2,
        top_k=1,
        neighbor_mask=torch.eye(2, dtype=torch.bool),
    )
    net.use_vrc_collaboration = True
    hidden = net.hidden
    with torch.no_grad():
        # actor_head last layer is zero-initialized: logits = bias [0, 0.6].
        net.actor_head[-1].weight.zero_()
        net.actor_head[-1].bias.copy_(torch.tensor([0.0, 0.6]))
        # msg_encoder: identity on the first 16 inputs (14 features + age +
        # delay); ReLU keeps the positive message features.
        msg_width = controller.MSG_FEATURE_DIM + 2
        msg_weight = torch.zeros(hidden, msg_width)
        msg_weight[:msg_width, :msg_width] = torch.eye(msg_width)
        net.msg_encoder[0].weight.copy_(msg_weight)
        net.msg_encoder[0].bias.zero_()
        # context_projection: identity so the selected message vector is the
        # collaborator context.
        net.context_projection.weight.copy_(torch.eye(hidden))
        # collab_bias: identity → ReLU → row [0, +1] on action 1.
        net.collab_bias[0].weight.copy_(torch.eye(hidden))
        net.collab_bias[0].bias.zero_()
        collab_weight = torch.zeros(2, hidden)
        collab_weight[1, 1] = 1.0
        net.collab_bias[2].weight.copy_(collab_weight)
        net.collab_bias[2].bias.zero_()
    net.eval()
    return net


def _phase_features(pressure):
    features = np.zeros((2, 2, controller.PHASE_FEATURES), dtype=np.float32)
    features[:, :, 5] = np.asarray(pressure, dtype=np.float32)
    return features


def _record(sim_time, candidate_mask, message_features, actions):
    # Agent b has only ONE valid action (act_dim=2) so the offline legality
    # check must use the action index, not the agent index, against counts.
    return {
        "simulation_time": float(sim_time),
        "observations": np.zeros((2, 8), dtype=np.float32),
        "valid_counts": np.array([2, 1], dtype=np.int64),
        "action_masks": np.array(
            [[True, True], [True, False]], dtype=bool
        ),
        "phase_features": _phase_features([0.0, -1.0]),
        "candidate_mask": np.asarray(candidate_mask, dtype=bool),
        "message_features": np.asarray(message_features, dtype=np.float32),
        "message_age": np.zeros((2, 2), dtype=np.float32),
        "message_delay": np.zeros((2, 2), dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
    }


def _records():
    """Two decisions: one with a real candidate set, one cold-start empty."""
    message_features = np.zeros(
        (2, 2, controller.MSG_FEATURE_DIM), dtype=np.float32
    )
    # agent 0 receives from agent 1 and vice versa; dim 1 = 2.0 drives the
    # collab bias to [0, +2] on the Full path.
    message_features[0, 1, 1] = 2.0
    message_features[1, 0, 1] = 2.0
    candidate = np.array([[False, True], [True, False]], dtype=bool)
    empty = np.zeros((2, 2), dtype=bool)
    return [
        _record(0.0, candidate, message_features, actions=[1, 0]),
        _record(5.0, empty, np.zeros_like(message_features), actions=[0, 0]),
    ]


def test_prior_flip_rate_zero_at_alpha_zero_and_increases():
    net = _make_vrc_network()
    scan = scan_mod.scan_alphas(net, [_records()], alphas=[0.0, 0.1, 1.0], top_k=1)
    rows = scan["alpha_scan"]
    assert rows[0.0]["prior_flip_rate"] == pytest.approx(0.0)
    assert rows[0.1]["prior_flip_rate"] == pytest.approx(0.0)
    # Only agent a flips (agent b has a single valid action) on both records.
    assert rows[1.0]["prior_flip_rate"] == pytest.approx(0.5)
    assert rows[1.0]["prior_flip_rate"] > rows[0.1]["prior_flip_rate"]


def test_fixed_fake_data_exact_metrics_and_gate():
    net = _make_vrc_network()
    scan = scan_mod.scan_alphas(net, [_records()], alphas=[1.0], top_k=1)
    row = scan["alpha_scan"][1.0]
    # Full flips on decision 1 for agent a (action 1 vs NoCollab action 0),
    # not for agent b (single valid action) nor on the cold-start decision 2
    # → 1 flip / 4 rows = 0.25.
    assert row["argmax_flip"] == pytest.approx(0.25)
    assert row["illegal_action_rate"] == pytest.approx(0.0)
    assert row["selection_nonlocal"] == pytest.approx(1.0)
    assert row["selection_self"] == pytest.approx(0.0)
    assert row["probe_topk_churn"] == pytest.approx(1.0)
    assert 0.001 <= row["mean_kl"] <= 1.0
    assert row["top1_top2_margin"] > 0.0
    assert row["gate"]["overall"] == "PASS"
    assert row["gate"]["failures"] == []


def test_selection_rule_picks_alpha_one_when_it_passes():
    net = _make_vrc_network()
    scan = scan_mod.scan_alphas(
        net, [_records()], alphas=[1.0, 0.5, 0.3, 0.1], top_k=1
    )
    selection = scan["selection"]
    # At α<1 the pressure prior is too weak to flip NoCollab vs local
    # (prior_flip_rate = 0) AND the argmax flip collapses to 0, so only α=1.0
    # passes the structural gate with prior_flip_rate ≥ 0.05.
    assert selection["alpha_selected"] == 1.0
    assert selection["candidates"] == [1.0]
    assert scan["alpha_scan"][1.0]["gate"]["overall"] == "PASS"
    assert scan["alpha_scan"][0.5]["gate"]["overall"] == "FAIL"


def test_no_alpha_passes_returns_none():
    net = _make_vrc_network()
    with torch.no_grad():
        net.collab_bias[2].weight.zero_()  # Full == NoCollab → no argmax flip
    scan = scan_mod.scan_alphas(net, [_records()], alphas=[1.0, 0.5, 0.1], top_k=1)
    selection = scan["selection"]
    assert selection["alpha_selected"] is None
    assert selection["candidates"] == []
    for alpha in (1.0, 0.5, 0.1):
        assert scan["alpha_scan"][alpha]["gate"]["overall"] == "FAIL"
        assert "argmax_flip" in scan["alpha_scan"][alpha]["gate"]["failures"]


def test_probe_log_roundtrip_and_top_k_validation(tmp_path):
    net = _make_vrc_network()
    seed = _records()
    arrays = {
        key: np.stack([np.asarray(record[key]) for record in seed], axis=0)
        for key in scan_mod.PROBE_KEYS
    }
    np.savez_compressed(tmp_path / "probe_log_66501.npz", **arrays)
    files, records_by_seed = scan_mod.load_probe_records(tmp_path)
    assert len(files) == 1
    assert len(records_by_seed) == 1
    scan = scan_mod.scan_alphas(net, records_by_seed, alphas=[1.0], top_k=1)
    assert scan["alpha_scan"][1.0]["gate"]["overall"] == "PASS"
    with pytest.raises(ValueError, match="does not match"):
        scan_mod.scan_alphas(net, records_by_seed, alphas=[1.0], top_k=5)


def test_report_contains_frozen_metrics_and_k_recommendation(tmp_path):
    net = _make_vrc_network()
    scan = scan_mod.scan_alphas(net, [_records()], alphas=[1.0, 0.5, 0.3, 0.1], top_k=1)
    report = scan_mod.build_report(
        checkpoint_path="/tmp/fake.pt",
        probe_log_dir=str(tmp_path),
        probe_files=[],
        checkpoint={"format_version": 18, "training_config": {"pressure_prior_scale": 1.0}},
        scan=scan,
        top_k=1,
    )
    assert report["selection"]["alpha_selected"] == 1.0
    assert report["conclusion"]["status"] == "PASS"
    assert report["k_freeze_recommendation"]["frozen"] is True
    assert set(report["alpha_scan"]) == {"1", "0.5", "0.3", "0.1"}
    for key in (
        "argmax_flip",
        "mean_kl",
        "collab_logits_magnitude_ratio",
        "top1_top2_margin",
        "illegal_action_rate",
        "selection_nonlocal",
        "selection_self",
        "probe_topk_churn",
        "prior_flip_rate",
    ):
        assert key in report["alpha_scan"]["1"]
    assert "gate" in report["alpha_scan"]["1"]
