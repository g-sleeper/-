"""Unit tests for algorithms/coslight/vrc_gate_report.py (plan Task 1.3).

Pure function-level tests (fake 2x2 network + fixed tensors; no SUMO, no
real checkpoint) that assert the six structural gates and diagnostics are
deterministically reproducible.
"""

import json

import numpy as np
import pytest
import torch

from algorithms.coslight import controller
from algorithms.coslight import vrc_gate_report as gate


def _make_fake_network():
    """Deterministic 2-agent / 3-action VRC network with a crafted collab bias.

    actor_head / phase heads are zeroed so the only action-logit signal is the
    pressure prior plus the action-dependent collaborator bias, making the
    Full vs NoCollab difference exactly the collaboration term.
    """
    torch.manual_seed(123)
    net = controller.CoSLightNetwork(num_agents=2, obs_dim=8, act_dim=3, top_k=2)
    net.use_vrc_collaboration = True
    net.use_local_actor_encoder = True
    net.use_pressure_prior = True
    net.pressure_prior_scale = 1.0
    net.hold_prior_bias = 1e-6
    with torch.no_grad():
        net.actor_head[-1].weight.zero_()
        net.actor_head[-1].bias.zero_()
        net.phase_actor_head[-1].weight.zero_()
        net.phase_actor_head[-1].bias.zero_()
        net.collab_bias[0].weight.copy_(torch.eye(net.hidden) * 2.0)
        net.collab_bias[0].bias.zero_()
        second = torch.zeros(net.act_dim, net.hidden)
        second[1, 0] = 3.0  # action 1 receives +3 * first ctx component
        net.collab_bias[2].weight.copy_(second)
        net.collab_bias[2].bias.zero_()
    net.eval()
    return net


def _fake_probe_data():
    """Fixed [T=4, a=2, na=3] probe npz payload (Task 1.2 schema, 10 keys)."""
    time_steps, agents, action_dim = 4, 2, 3
    obs_dim = 8
    phase_dim = controller.PHASE_FEATURES
    message_dim = controller.MSG_FEATURE_DIM
    torch.manual_seed(7)
    observations = torch.randn(time_steps, agents, obs_dim, dtype=torch.float32)
    message_features = torch.randn(
        time_steps, agents, agents, message_dim, dtype=torch.float32
    )
    message_age = torch.rand(time_steps, agents, agents, dtype=torch.float32)
    message_delay = torch.rand(time_steps, agents, agents, dtype=torch.float32)
    phase_features = torch.zeros(
        time_steps, agents, action_dim, phase_dim, dtype=torch.float32
    )
    phase_features[..., 5] = 1.0  # pressure feature = 1 for every action
    phase_features[..., 6] = 0.0

    candidate_mask = np.zeros((time_steps, agents, agents), dtype=bool)
    candidate_mask[0, 0, 1] = True
    candidate_mask[0, 1, 0] = True
    candidate_mask[1, 0, 1] = True
    # t2: both candidate sets empty (cold-start moment)
    candidate_mask[3, 0, 1] = True
    candidate_mask[3, 1, 0] = True

    return {
        "simulation_time": np.arange(time_steps, dtype=np.float64),
        "observations": observations.numpy(),
        "valid_counts": np.full((time_steps, agents), action_dim, dtype=np.int64),
        "action_masks": np.ones(
            (time_steps, agents, action_dim), dtype=bool
        ),
        "phase_features": phase_features.numpy(),
        "candidate_mask": candidate_mask,
        "message_features": message_features.numpy(),
        "message_age": message_age.numpy(),
        "message_delay": message_delay.numpy(),
        "actions": np.zeros((time_steps, agents), dtype=np.int64),
    }


def _save_checkpoint(net, path):
    checkpoint = {
        "format_version": 18,
        "model_config": {
            "num_agents": 2,
            "obs_dim": 8,
            "act_dim": 3,
            "top_k": 2,
            "hidden": net.hidden,
        },
        "training_config": {
            "pressure_prior_scale": 1.0,
            "hold_prior_bias": 1e-6,
        },
        "neighbor_mask": net.neighbor_mask,
        "model_state_dict": net.state_dict(),
    }
    torch.save(checkpoint, path)
    return checkpoint


def _dummy_logits(shape=(2, 2, 3)):
    return torch.zeros(*shape)


def test_argmax_flip_and_illegal_action_rate_pure():
    full = torch.tensor(
        [[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]]
    )
    nocollab = torch.tensor(
        [[[0.0, 10.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]]
    )
    local = torch.zeros_like(full)
    valid_counts = torch.tensor([[3, 3, 3]])
    action_masks = torch.ones(1, 3, 3, dtype=torch.bool)
    collaborators = torch.tensor([[[1, -1], [0, -1], [-1, -1]]])

    metrics = gate.compute_gate_metrics(
        full_logits=full,
        nocollab_logits=nocollab,
        local_logits=local,
        valid_counts=valid_counts,
        action_masks=action_masks,
        collaborators=collaborators,
    )
    # masked argmax: full [0,1,2] vs nocollab [1,1,2] -> only row 0 flips.
    assert metrics["argmax_flip"] == pytest.approx(1 / 3)
    # raw full argmax [0,1,2] is legal for all rows.
    assert metrics["illegal_action_rate"] == pytest.approx(0.0)

    masked = action_masks.clone()
    masked[0, 0, 0] = False  # raw argmax 0 is now illegal for row 0
    metrics_illegal = gate.compute_gate_metrics(
        full_logits=full,
        nocollab_logits=nocollab,
        local_logits=local,
        valid_counts=valid_counts,
        action_masks=masked,
        collaborators=collaborators,
    )
    assert metrics_illegal["illegal_action_rate"] == pytest.approx(1 / 3)


def test_mean_kl_matches_manual_formula():
    full = torch.tensor([[[2.0, 0.0, 0.0]]])
    nocollab = torch.tensor([[[0.0, 0.0, 0.0]]])
    local = torch.zeros_like(full)
    valid_counts = torch.tensor([[3]])
    action_masks = torch.ones(1, 1, 3, dtype=torch.bool)
    collaborators = torch.tensor([[[1, -1]]])

    metrics = gate.compute_gate_metrics(
        full_logits=full,
        nocollab_logits=nocollab,
        local_logits=local,
        valid_counts=valid_counts,
        action_masks=action_masks,
        collaborators=collaborators,
    )
    p = torch.softmax(full[0, 0], dim=-1)
    q = torch.softmax(nocollab[0, 0], dim=-1)
    expected = float((p * (torch.log(p) - torch.log(q))).sum())
    assert metrics["mean_kl"] == pytest.approx(expected, rel=1e-6)


def test_selection_stats_and_churn_pure():
    logits = _dummy_logits((2, 2, 3))
    valid_counts = torch.full((2, 2), 3)
    action_masks = torch.ones(2, 2, 3, dtype=torch.bool)

    collaborators = torch.tensor(
        [[[1, 2], [1, -1]], [[1, -1], [0, 2]]]
    )
    metrics = gate.compute_gate_metrics(
        full_logits=logits,
        nocollab_logits=logits,
        local_logits=logits,
        valid_counts=valid_counts,
        action_masks=action_masks,
        collaborators=collaborators,
    )
    # 6 selected slots; t0 agent1 selects itself (index 1) -> self 1/6.
    assert metrics["selection_nonlocal"] == pytest.approx(5 / 6)
    assert metrics["selection_self"] == pytest.approx(1 / 6)
    # churn: agent0 {1,2}->{1} = 0.5; agent1 {1}->{0,2} = 1.0; mean 0.75.
    assert metrics["probe_topk_churn"] == pytest.approx(0.75)

    self_collabs = torch.tensor([[[0, 1], [-1, -1]]])
    metrics_self = gate.compute_gate_metrics(
        full_logits=logits[:1],
        nocollab_logits=logits[:1],
        local_logits=logits[:1],
        valid_counts=valid_counts[:1],
        action_masks=action_masks[:1],
        collaborators=self_collabs,
    )
    assert metrics_self["selection_self"] == pytest.approx(0.5)
    assert metrics_self["selection_nonlocal"] == pytest.approx(0.5)


def test_collab_magnitude_ratio_pure():
    full = torch.tensor([[[3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]])
    nocollab = torch.ones(1, 2, 3)
    local = torch.zeros(1, 2, 3)
    valid_counts = torch.full((1, 2), 3)
    action_masks = torch.ones(1, 2, 3, dtype=torch.bool)
    collaborators = torch.tensor([[[1, -1], [0, -1]]])

    metrics = gate.compute_gate_metrics(
        full_logits=full,
        nocollab_logits=nocollab,
        local_logits=local,
        valid_counts=valid_counts,
        action_masks=action_masks,
        collaborators=collaborators,
    )
    # mean|z^collab| = (2+1+1+1+1+1)/6 = 7/6; mean|z^pressure| = 1.
    assert metrics["collab_logits_magnitude_ratio"] == pytest.approx(7 / 6)


def test_load_checkpoint_model_roundtrip(tmp_path):
    net = _make_fake_network()
    path = tmp_path / "fake.pt"
    _save_checkpoint(net, path)

    loaded, checkpoint = gate.load_checkpoint_model(path, top_k=2)
    assert loaded.use_vrc_collaboration is True
    assert loaded.use_learned_topk_collaboration is True
    assert loaded.use_local_actor_encoder is True
    assert loaded.use_pressure_prior is True
    assert loaded.pressure_prior_scale == pytest.approx(1.0)
    assert loaded.hold_prior_bias == pytest.approx(1e-6)
    assert checkpoint["format_version"] == 18

    # The loaded model must reproduce the original forward outputs.
    data = _fake_probe_data()
    tensors = gate._probe_tensors(net, data)
    for scale in (1.0, 0.5, 0.0):
        before = gate.recompute_logits(
            net, tensors["observations"], tensors["phase_features"],
            tensors["candidate_mask"], tensors["message_features"],
            tensors["message_age"], tensors["message_delay"], scale,
        )["action_logits"]
        after = gate.recompute_logits(
            loaded, tensors["observations"], tensors["phase_features"],
            tensors["candidate_mask"], tensors["message_features"],
            tensors["message_age"], tensors["message_delay"], scale,
        )["action_logits"]
        assert torch.allclose(before, after, atol=1e-6)


def test_load_checkpoint_model_rejects_top_k_mismatch(tmp_path):
    net = _make_fake_network()
    path = tmp_path / "fake.pt"
    _save_checkpoint(net, path)
    with pytest.raises(ValueError, match="top-k"):
        gate.load_checkpoint_model(path, top_k=3)


def test_validate_probe_data_rejects_self_diagonal():
    net = _make_fake_network()
    data = _fake_probe_data()
    data["candidate_mask"][0, 0, 0] = True  # violates i not in C_i(t)
    with pytest.raises(ValueError, match="self diagonal"):
        gate._validate_probe_data(net, data, "probe log")


def test_validate_probe_data_rejects_missing_keys():
    net = _make_fake_network()
    data = _fake_probe_data()
    del data["message_delay"]
    with pytest.raises(ValueError, match="missing keys"):
        gate._validate_probe_data(net, data, "probe log")


def test_end_to_end_gate_report_is_reproducible(tmp_path):
    net = _make_fake_network()
    checkpoint = _save_checkpoint(net, tmp_path / "fake.pt")
    data = _fake_probe_data()
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    for seed in ("66501", "66502"):
        np.savez_compressed(probe_dir / f"probe_log_{seed}.npz", **data)

    report = gate.build_report(
        net,
        probe_dir,
        alphas=[1.0, 0.5, 0.3, 0.1],
        checkpoint_path=tmp_path / "fake.pt",
        checkpoint=checkpoint,
    )
    report_again = gate.build_report(
        net,
        probe_dir,
        alphas=[1.0, 0.5, 0.3, 0.1],
        checkpoint_path=tmp_path / "fake.pt",
        checkpoint=checkpoint,
    )
    # Deterministic: two runs on the same inputs produce identical output.
    assert json.dumps(report, sort_keys=True) == json.dumps(
        report_again, sort_keys=True
    )

    gates = report["gates"]
    assert set(gates) == set(gate.GATE_NAMES)
    # Fixed tensors + crafted weights -> exact reproducible gate values.
    assert gates["argmax_flip"]["value"] == pytest.approx(0.25)
    assert gates["illegal_action_rate"]["value"] == pytest.approx(0.0)
    assert gates["selection_nonlocal"]["value"] == pytest.approx(1.0)
    assert gates["selection_self"]["value"] == pytest.approx(0.0)
    assert gates["probe_topk_churn"]["value"] == pytest.approx(2 / 3)
    assert gates["mean_kl"]["value"] == pytest.approx(0.0394387, rel=1e-4)
    assert all(entry["pass"] for entry in gates.values())
    assert report["step_a_pass"] is True

    diagnostics = report["diagnostics"]
    assert diagnostics["collab_logits_magnitude_ratio"] == pytest.approx(
        0.0919805, rel=1e-4
    )
    assert diagnostics["top1_top2_margin"] == pytest.approx(0.2759414, rel=1e-4)

    assert report["num_seeds"] == 2
    assert report["seeds"] == ["66501", "66502"]
    for seed in report["seeds"]:
        entry = report["per_seed"][seed]
        assert entry["decision_moments"] == 4
        assert entry["valid_rows"] == 8
        assert entry["candidate_cardinality"]["mean"] == pytest.approx(0.625)
        assert entry["nonempty_candidate_row_fraction"] == pytest.approx(0.625)
        assert entry["selected_row_fraction"] == pytest.approx(0.625)
        assert entry["probe_topk_churn"] == pytest.approx(2 / 3)

    assert [entry["alpha"] for entry in report["alpha_scan"]] == [1.0, 0.5, 0.3, 0.1]
    assert all(entry["gates_pass"] for entry in report["alpha_scan"])


def test_nocollab_probe_log_matches_all_false_recompute(tmp_path):
    net = _make_fake_network()
    checkpoint = _save_checkpoint(net, tmp_path / "fake.pt")
    data = _fake_probe_data()
    probe_dir = tmp_path / "probe"
    nocollab_dir = tmp_path / "nocollab"
    probe_dir.mkdir()
    nocollab_dir.mkdir()

    nocollab_data = dict(data)
    nocollab_data["candidate_mask"] = np.zeros_like(data["candidate_mask"])
    nocollab_data["message_features"] = np.zeros_like(data["message_features"])
    nocollab_data["message_age"] = np.zeros_like(data["message_age"])
    nocollab_data["message_delay"] = np.zeros_like(data["message_delay"])
    for seed in ("66501",):
        np.savez_compressed(probe_dir / f"probe_log_{seed}.npz", **data)
        np.savez_compressed(nocollab_dir / f"probe_log_{seed}.npz", **nocollab_data)

    default = gate.build_report(net, probe_dir, checkpoint=checkpoint)
    with_nocollab = gate.build_report(
        net, probe_dir, nocollab_probe_dir=nocollab_dir, checkpoint=checkpoint
    )
    # The separate no-collab rollout tensors are all-False/zero, so the
    # NoCollab recompute must be numerically identical to the default path.
    for name in gate.GATE_NAMES:
        assert default["gates"][name]["value"] == pytest.approx(
            with_nocollab["gates"][name]["value"], abs=1e-6
        )
    assert default["step_a_pass"] == with_nocollab["step_a_pass"]




def test_stored_collaborators_override_offline_recompute():
    net = _make_fake_network()
    data = _fake_probe_data()
    # Without stored selections, artifacts use offline recomputation and the
    # deterministic PL argmax produces non-empty selections somewhere.
    artifacts = gate.compute_seed_artifacts(net, data)
    recomputed = artifacts["variants"][1.0]["collaborators"]
    assert bool((recomputed != -1).any())

    # Rollout-time stored selections must be used verbatim (churn etc. then
    # reflect what the policy actually selected).
    stored = torch.full((4, 2, 2), -1, dtype=torch.long)
    data["collaborators"] = stored.numpy()
    artifacts = gate.compute_seed_artifacts(net, data)
    assert torch.equal(
        artifacts["variants"][1.0]["collaborators"], stored
    )

    # Missing collaborators remain accepted (backward compatible).
    data.pop("collaborators")
    artifacts = gate.compute_seed_artifacts(net, data)
    assert bool((artifacts["variants"][1.0]["collaborators"] != -1).any())


def test_validate_probe_data_rejects_bad_collaborator_shape():
    net = _make_fake_network()
    data = _fake_probe_data()
    data["collaborators"] = np.zeros((4, 2, 3), dtype=np.int64)
    with pytest.raises(ValueError, match="collaborators"):
        gate._validate_probe_data(net, data, "probe log")


if __name__ == "__main__":
    # Calibration runner: print the golden values produced by the fixed fake
    # network + tensors (used to lock the pytest.approx assertions above).
    net = _make_fake_network()
    data = _fake_probe_data()
    artifacts = gate.compute_seed_artifacts(net, data)
    metrics = gate.compute_gate_metrics(
        full_logits=artifacts["variants"][1.0]["full_logits"],
        nocollab_logits=artifacts["variants"][1.0]["nocollab_logits"],
        local_logits=artifacts["variants"][1.0]["local_logits"],
        valid_counts=artifacts["valid_counts"],
        action_masks=artifacts["action_masks"],
        collaborators=artifacts["variants"][1.0]["collaborators"],
    )
    print(json.dumps(metrics, indent=2, default=str))




def test_recompute_logits_masks_illegal_slots(tmp_path):
    """Gate recompute must return logits whose argmax respects legal slots."""
    net = _make_fake_network()
    with torch.no_grad():
        net.collab_bias[0].weight.zero_()
        net.collab_bias[0].bias.zero_()
        net.collab_bias[2].weight.zero_()
        net.collab_bias[2].bias.zero_()
    net.eval()
    data = _fake_probe_data()
    data["valid_counts"] = np.full_like(data["valid_counts"], 2)
    data["action_masks"][..., 2] = False
    # Pressure prior prefers the illegal action 2 on every decision moment.
    data["phase_features"][..., 5] = 0.0
    data["phase_features"][..., 2, 5] = 5.0
    tensors = gate._probe_tensors(net, data)

    raw = gate.recompute_logits(
        net,
        tensors["observations"],
        tensors["phase_features"],
        tensors["candidate_mask"],
        tensors["message_features"],
        tensors["message_age"],
        tensors["message_delay"],
        1.0,
    )["action_logits"]
    # Legacy recompute (no masks): the raw argmax prefers illegal action 2.
    assert bool((torch.argmax(raw, dim=-1) == 2).any())

    masked = gate.recompute_logits(
        net,
        tensors["observations"],
        tensors["phase_features"],
        tensors["candidate_mask"],
        tensors["message_features"],
        tensors["message_age"],
        tensors["message_delay"],
        1.0,
        valid_counts=tensors["valid_counts"],
        action_masks=tensors["action_masks"],
    )["action_logits"]
    assert bool((torch.argmax(masked, dim=-1) < 2).all())

    # The full variant produced by compute_seed_artifacts must also be masked:
    # build_report feeds it straight into compute_gate_metrics.
    artifacts = gate.compute_seed_artifacts(net, data, pressure_scales=[1.0])
    full_variant = artifacts["variants"][1.0]["full_logits"]
    assert bool((torch.argmax(full_variant, dim=-1) < 2).all())

    metrics = gate.compute_gate_metrics(
        full_logits=masked,
        nocollab_logits=masked,
        local_logits=masked,
        valid_counts=tensors["valid_counts"],
        action_masks=tensors["action_masks"],
        collaborators=torch.full((4, 2, 2), -1, dtype=torch.long),
    )
    assert metrics["illegal_action_rate"] == pytest.approx(0.0)


def test_load_checkpoint_model_v19_collab_gate_roundtrip(tmp_path):
    """V19 checkpoint 记录 collab_gate=on；离线加载后 gate 生效且
    recompute_logits 与原始网络逐位一致（offline/online 可复现）。"""
    net = _make_fake_network()
    net.use_collab_gate = True
    path = tmp_path / "fake-v19-gate.pt"
    checkpoint = {
        "format_version": 19,
        "model_config": {
            "num_agents": 2,
            "obs_dim": 8,
            "act_dim": 3,
            "top_k": 2,
            "hidden": net.hidden,
            "collab_gate": "on",
        },
        "training_config": {
            "pressure_prior_scale": 1.0,
            "hold_prior_bias": 1e-6,
        },
        "neighbor_mask": net.neighbor_mask,
        "model_state_dict": net.state_dict(),
    }
    torch.save(checkpoint, path)

    loaded, _ = gate.load_checkpoint_model(path, top_k=2)
    assert loaded.use_collab_gate is True

    data = _fake_probe_data()
    tensors = gate._probe_tensors(net, data)
    before = gate.recompute_logits(
        net, tensors["observations"], tensors["phase_features"],
        tensors["candidate_mask"], tensors["message_features"],
        tensors["message_age"], tensors["message_delay"], 1.0,
    )["action_logits"]
    after = gate.recompute_logits(
        loaded, tensors["observations"], tensors["phase_features"],
        tensors["candidate_mask"], tensors["message_features"],
        tensors["message_age"], tensors["message_delay"], 1.0,
    )["action_logits"]
    assert torch.allclose(before, after, atol=1e-6)
