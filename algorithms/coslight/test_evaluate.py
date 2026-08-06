import json
import os
import random
from types import SimpleNamespace

import numpy as np
import torch

import pytest

from algorithms.coslight import evaluate


def test_tripinfo_metrics_separate_completed_and_unfinished_trips(tmp_path):
    tripinfo = tmp_path / "tripinfo.xml"
    tripinfo.write_text(
        """<?xml version="1.0"?>
<tripinfos>
  <tripinfo id="done-1" arrival="20" duration="10" waitingTime="2" timeLoss="3"/>
  <tripinfo id="done-2" arrival="30" duration="20" waitingTime="4" timeLoss="7"/>
  <tripinfo id="open" arrival="-1" duration="8" waitingTime="6" timeLoss="5"/>
</tripinfos>
""",
        encoding="utf-8",
    )

    metrics = evaluate._parse_tripinfo(tripinfo)

    assert metrics["trip_records"] == 3
    assert metrics["completed_trips"] == 2
    assert metrics["unfinished_trips"] == 1
    assert metrics["completion_rate"] == pytest.approx(2 / 3)
    assert metrics["completed_duration_mean_s"] == pytest.approx(15.0)
    assert metrics["completed_waiting_mean_s"] == pytest.approx(3.0)
    assert metrics["completed_time_loss_mean_s"] == pytest.approx(5.0)
    assert metrics["unfinished_waiting_total_s"] == pytest.approx(6.0)
    assert metrics["all_waiting_total_s"] == pytest.approx(12.0)
    assert metrics["all_time_loss_total_s"] == pytest.approx(15.0)


def test_official_fixed_uses_sumo_fixed_control():
    fixed = evaluate._simulation_config(
        method="fixed",
        intersections=("demo_1",),
        period="off_peak",
        duration=60,
        seed=101,
    )
    random = evaluate._simulation_config(
        method="random",
        intersections=("demo_1",),
        period="off_peak",
        duration=60,
        seed=101,
    )

    assert fixed.control_mode == "fixed"
    assert fixed.algorithm_module == ""
    assert random.control_mode == "algorithm"
    assert random.algorithm_module == "algorithms.coslight"


def test_summary_reports_paired_delta_against_fixed():
    rows = [
        {"method": "fixed", "seed": 1, "waiting": 100.0, "arrived": 10},
        {"method": "fixed", "seed": 2, "waiting": 120.0, "arrived": 11},
        {"method": "model", "seed": 1, "waiting": 80.0, "arrived": 12},
        {"method": "model", "seed": 2, "waiting": 90.0, "arrived": 13},
    ]

    summary = evaluate._summarize(rows)

    assert summary["model"]["waiting"]["mean"] == pytest.approx(85.0)
    assert summary["model"]["paired_vs_fixed"]["waiting_mean_delta"] == pytest.approx(
        -25.0
    )
    assert summary["model"]["paired_vs_fixed"]["arrived_mean_delta"] == pytest.approx(
        2.0
    )


def test_evaluation_rejects_directory_output_before_starting_sumo(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(["--methods", "fixed", "--output", str(tmp_path)])


def test_cloud_evaluation_requires_model_and_topology(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods",
                "fixed",
                "--cloud-mode",
                "regional_rule",
                "--output",
                str(tmp_path / "evaluation.json"),
            ]
        )


def test_evaluation_rejects_negative_pressure_shield_margin(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods",
                "fixed",
                "--pressure-shield-margin",
                "-0.1",
                "--output",
                str(tmp_path / "evaluation.json"),
            ]
        )


def test_evaluation_rejects_nan_residual_pressure_floor(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods",
                "fixed",
                "--residual-min-best-pressure",
                "nan",
                "--output",
                str(tmp_path / "evaluation.json"),
            ]
        )


@pytest.mark.parametrize("value", ["-0.1", "nan", "inf"])
def test_evaluation_rejects_invalid_switch_logit_margin(tmp_path, value):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods",
                "fixed",
                "--switch-logit-margin",
                value,
                "--output",
                str(tmp_path / "evaluation.json"),
            ]
        )



def test_scenario_preset_and_intersections_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods", "fixed",
                "--scenario-preset", "east_dense",
                "--intersections", "demo_1",
                "--output", str(tmp_path / "evaluation.json"),
            ]
        )


def test_invalid_intersections_rejected_at_startup(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods", "fixed",
                "--intersections", "demo_1,foo",
                "--output", str(tmp_path / "evaluation.json"),
            ]
        )


def test_unknown_scenario_preset_rejected_by_choices(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods", "fixed",
                "--scenario-preset", "nope",
                "--output", str(tmp_path / "evaluation.json"),
            ]
        )


def test_v2x_collab_active_rejected_at_startup(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods", "fixed",
                "--v2x-collab",
                "--v2x-collab-mode", "active",
                "--output", str(tmp_path / "evaluation.json"),
            ]
        )


# --- Task 3.1: --vrc-mode nocollab evaluate 入口收口 ---


def _vrc_request(tmp_path, *, vrc_mode="nocollab"):
    """Minimal _run_evaluation job dict mirroring main()'s job schema."""
    return {
        "method": "fixed",
        "seed": 1,
        "intersection_ids": ("demo_1",),
        "period": "off_peak",
        "duration": 60,
        "top_k": 5,
        "policy_seed": 42,
        "reward_mode": "pressure",
        "max_green_factor": 2.0,
        "pressure_shield_margin": 1.0,
        "residual_min_best_pressure": 1.0,
        "switch_logit_margin": 1.0,
        "vehicle_guidance": "off",
        "cloud_mode": "off",
        "cloud_topology": "",
        "cloud_update_interval": 60.0,
        "cloud_max_weight": 1.2,
        "cloud_target_queue": 0.01,
        "cloud_spill_threshold": 0.7,
        "cloud_min_platoon_vehicles": 1,
        "cloud_platoon_lead": 15.0,
        "cloud_platoon_lag": 15.0,
        "cloud_hold_cooldown": 0.0,
        "checkpoint": str(tmp_path / "checkpoint.pt"),
        "v2x_log": "",
        "v2x_collab": False,
        "v2x_collab_mode": "shadow",
        "v2x_guidance_mode": "threshold",
        "scope_source": "cli",
        "scope_preset_id": "",
        "scope_managed_ids": ["demo_1"],
        "step_length": 0.05,
        "ai_frame_interval": 1.0,
        "vrc_mode": vrc_mode,
        "vrc_probe_log": "",
        "vrc_ttl_s": 10.0,
        "v2x_penetration": 1.0,
        "v2x_capability_seed": 0,
        "v2x_network_seed": 0,
        "v2x_default_latency_ms": 20.0,
        "v2x_latency_jitter_ms": 0.0,
        "v2x_drop_rate": 0.0,
        "v2x_interval_s": 5.0,
    }


class _FakeSnapshot:
    state = "COMPLETED"
    metrics = SimpleNamespace(
        active_vehicles=2,
        departed_vehicles=3,
        arrived_vehicles=2,
        remaining_vehicles=1,
        halting_vehicles=0,
        total_waiting_time=5.0,
        mean_speed=10.0,
        fuel_consumed_mg=100.0,
        hard_braking_events=0,
    )


class _FakeSimulationManager:
    TRIPINFO = (
        '<?xml version="1.0"?>\n<tripinfos>\n'
        '  <tripinfo id="done-1" arrival="20" duration="10" '
        'waitingTime="2" timeLoss="3"/>\n'
        '</tripinfos>\n'
    )

    def __init__(self, session_root):
        self.session_root = session_root
        self.session_id = "fake-session"

    def start(self, config):
        trip_dir = self.session_root / self.session_id
        trip_dir.mkdir(parents=True, exist_ok=True)
        (trip_dir / "tripinfo.xml").write_text(self.TRIPINFO, encoding="utf-8")
        return self.session_id

    def wait(self, session_id, timeout):
        return _FakeSnapshot()


class _DoneFuture:
    def __init__(self, row):
        self._row = row

    def result(self):
        return self._row


class _SyncPool:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, *args, **kwargs):
        return _DoneFuture(fn(*args, **kwargs))


@pytest.fixture
def preserved_rng():
    """_run_evaluation 会重设全局 RNG 与 torch 线程数，测试后恢复。"""
    random_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    num_threads = torch.get_num_threads()
    yield
    random.setstate(random_state)
    np.random.set_state(numpy_state)
    torch.random.set_rng_state(torch_state)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)
    torch.set_num_threads(num_threads)


def test_vrc_mode_nocollab_requires_checkpoint(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods", "fixed",
                "--vrc-mode", "nocollab",
                "--output", str(tmp_path / "evaluation.json"),
            ]
        )


def test_vrc_mode_nocollab_mutually_exclusive_with_v2x_collab(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"placeholder")
    with pytest.raises(SystemExit, match="2"):
        evaluate.main(
            [
                "--methods", "fixed",
                "--vrc-mode", "nocollab",
                "--v2x-collab",
                "--checkpoint", str(checkpoint),
                "--output", str(tmp_path / "evaluation.json"),
            ]
        )


def test_vrc_mode_nocollab_sets_worker_env_and_records_vrc_mode(
    preserved_rng, monkeypatch, tmp_path
):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(
        evaluate,
        "SimulationManager",
        lambda: _FakeSimulationManager(tmp_path),
    )

    result = evaluate._run_evaluation(_vrc_request(tmp_path))

    assert result["status"] == "complete"
    assert result["vrc_mode"] == "nocollab"
    assert os.environ["COSLIGHT_VRC_MODE"] == "nocollab"
    assert os.environ["COSLIGHT_VRC_NOCOLLAB"] == "1"


def test_vrc_mode_nocollab_cli_runs_and_writes_vrc_mode(
    preserved_rng, monkeypatch, tmp_path
):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"placeholder")
    output = tmp_path / "evaluation.json"
    monkeypatch.setattr(
        evaluate,
        "SimulationManager",
        lambda: _FakeSimulationManager(tmp_path),
    )
    monkeypatch.setattr(evaluate, "ProcessPoolExecutor", _SyncPool)
    monkeypatch.setattr(evaluate, "as_completed", lambda futures: futures)

    code = evaluate.main(
        [
            "--methods", "fixed",
            "--episodes", "1",
            "--vrc-mode", "nocollab",
            "--checkpoint", str(checkpoint),
            "--output", str(output),
        ]
    )

    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["config"]["vrc_mode"] == "nocollab"
    assert report["runs"][0]["vrc_mode"] == "nocollab"
    assert os.environ["COSLIGHT_VRC_MODE"] == "nocollab"
    assert os.environ["COSLIGHT_VRC_NOCOLLAB"] == "1"


def test_v2x_paired_seeds_derives_per_episode_comm_seed(
    preserved_rng, monkeypatch, tmp_path
):
    """预注册 1.1：配对模式下 comm seed = traffic_seed + 1_000_000（逐 episode）。"""
    monkeypatch.setattr(os, "environ", dict(os.environ))
    output = tmp_path / "evaluation.json"
    monkeypatch.setattr(
        evaluate,
        "SimulationManager",
        lambda: _FakeSimulationManager(tmp_path),
    )
    monkeypatch.setattr(evaluate, "ProcessPoolExecutor", _SyncPool)
    monkeypatch.setattr(evaluate, "as_completed", lambda futures: futures)

    code = evaluate.main(
        [
            "--methods", "fixed",
            "--episodes", "2",
            "--seed", "5",
            "--v2x-paired-seeds",
            "--output", str(output),
        ]
    )

    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["config"]["v2x_paired_seeds"] is True
    runs = {int(row["seed"]): row for row in report["runs"]}
    for seed in (6, 7):
        assert runs[seed]["v2x_capability_seed"] == seed + 1_000_000
        assert runs[seed]["v2x_network_seed"] == seed + 1_000_000


def test_v2x_unpaired_seeds_keep_cli_values(
    preserved_rng, monkeypatch, tmp_path
):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    output = tmp_path / "evaluation.json"
    monkeypatch.setattr(
        evaluate,
        "SimulationManager",
        lambda: _FakeSimulationManager(tmp_path),
    )
    monkeypatch.setattr(evaluate, "ProcessPoolExecutor", _SyncPool)
    monkeypatch.setattr(evaluate, "as_completed", lambda futures: futures)

    code = evaluate.main(
        [
            "--methods", "fixed",
            "--episodes", "1",
            "--seed", "5",
            "--v2x-capability-seed", "7",
            "--v2x-network-seed", "8",
            "--output", str(output),
        ]
    )

    assert code == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["config"]["v2x_paired_seeds"] is False
    assert report["runs"][0]["v2x_capability_seed"] == 7
    assert report["runs"][0]["v2x_network_seed"] == 8
