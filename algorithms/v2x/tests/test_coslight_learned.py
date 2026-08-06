# algorithms/v2x/tests/test_coslight_learned.py
"""learned VRC 桥（Task 1.1）纯桥级测试：不依赖 SUMO。

覆盖冻结语义：
- candidate set = 已投递 ∧ age<TTL ∧ vrc_valid 且字段合法（j≠i）；
- nocollab（config=None）→ 全 False mask 与零张量、不启动 hub；
- penetration=0 → 无连接车辆 → derived features invalid → 移出候选集；
- 特征布局常量冻结（LOCAL=8、DERIVED=6、MSG=14）。
"""
from __future__ import annotations

import numpy as np
import pytest

from algorithms.v2x.adapters.coslight_learned import (
    LearnedV2XBridge,
    LOCAL_FEATURE_DIM,
    DERIVED_FEATURE_DIM,
    MSG_FEATURE_DIM,
)
from algorithms.v2x.config import V2XConfig
from algorithms.v2x.protocol import (
    VRC_LOCAL_FEATURE_DIM,
    VRC_DERIVED_FEATURE_DIM,
)

INIT = {
    "episode_id": "ep_vrc",
    "protocol_version": "2.0",
    "vehicle_types": {
        "passenger_car": {"type_id": "passenger_car",
                          "profile_id": "passenger", "vehicle_class": "passenger"},
    },
    "intersections": {
        "a": {"intersection_id": "a",
              "phases": {"1": {"green_seconds": 25.0, "yellow_seconds": 3.0,
                               "clearance_seconds": 2.0}},
              "lanes": {"A_0": {"lane_id": "A_0", "edge_id": "A",
                                "connection_signal_states": []}},
              "connections": [{"from_lane": "A_0", "to_lane": "B_0",
                               "movement": "through"}],
              "direct_neighbors": ["b"]},
        "b": {"intersection_id": "b", "phases": {},
              "lanes": {"B_0": {"lane_id": "B_0", "edge_id": "B",
                                "connection_signal_states": []}},
              "connections": [], "direct_neighbors": ["a"]},
    },
}


def _step(sim_time: float) -> dict:
    return {
        "episode_id": "ep_vrc",
        "step_id": int(sim_time),
        "simulation_time": sim_time,
        "intersections": {
            "a": {"current_phase": 1, "stage": "GREEN", "stage_elapsed": 1.0,
                  "lanes": {"A_0": {
                      "vehicle_count": 3.0, "halting_count": 1.0,
                      "occupancy": 0.2, "queue_length_m": 12.0,
                      "mean_speed": 6.0, "waiting_time": 4.0,
                      "connection_signal_states": [
                          {"connection_id": "c0", "movement": "through",
                           "downstream_lane_id": "B_0", "signal_state": "G"}]}}},
            "b": {"current_phase": 1, "stage": "GREEN", "stage_elapsed": 2.0,
                  "lanes": {"B_0": {
                      "vehicle_count": 5.0, "halting_count": 2.0,
                      "occupancy": 0.35, "queue_length_m": 20.0,
                      "mean_speed": 4.0, "waiting_time": 8.0,
                      "connection_signal_states": []}}},
        },
        "vehicles": {
            "car_a": {"type_id": "passenger_car",
                      "position": {"x_m": 10.0, "y_m": 10.0},
                      "motion": {"speed_mps": 6.0},
                      "location": {"road_id": "A", "lane_id": "A_0",
                                   "lane_index": 0, "lane_position_m": 50.0},
                      "route_edges": ["A", "B"],
                      "next_signal": {"intersection_id": "a", "distance_m": 60.0,
                                      "state": "G"},
                      "leader_gap_m": None, "follower_gap_m": None},
            "car_b": {"type_id": "passenger_car",
                      "position": {"x_m": 20.0, "y_m": 20.0},
                      "motion": {"speed_mps": 4.0},
                      "location": {"road_id": "B", "lane_id": "B_0",
                                   "lane_index": 0, "lane_position_m": 40.0},
                      "route_edges": ["B", "A"],
                      "next_signal": {"intersection_id": "b", "distance_m": 50.0,
                                      "state": "G"},
                      "leader_gap_m": None, "follower_gap_m": None},
        },
    }


@pytest.fixture(autouse=True)
def _ttl(monkeypatch):
    # 冻结 TTL=10s，避免受远程环境变量影响
    monkeypatch.setenv("COSLIGHT_VRC_TTL", "10.0")


def _init(bridge: LearnedV2XBridge, episode_id: str = "ep_vrc") -> None:
    bridge.on_initialize(INIT, run_id="run_vrc", episode_id=episode_id,
                         initial_sim_time=0.0)


def test_policy_tensors_candidate_set_filters_by_delivered_age_valid():
    bridge = LearnedV2XBridge(config=V2XConfig(
        penetration_rate=1.0, default_latency_ms=0.0, drop_rate=0.0))
    _init(bridge)
    # 冷启动：未投递 → C=∅
    tensors = bridge.policy_tensors(0.0, ["a", "b"])
    assert tensors["candidate_mask"].shape == (2, 2)
    assert not tensors["candidate_mask"].any()
    # t=0 发布扩展 SPaT（零延迟）；t=5 推进时 hub 投递 t=0 的消息
    bridge.on_step(_step(0.0), {})
    bridge.on_step(_step(5.0), {})
    tensors = bridge.policy_tensors(5.0, ["a", "b"])
    assert tensors["candidate_mask"][0, 1]       # a 可用 b 的 SPaT
    assert tensors["candidate_mask"][1, 0]       # b 可用 a 的 SPaT
    assert not tensors["candidate_mask"][0, 0]   # 不允许自环
    assert tensors["message_features"].shape == (2, 2, MSG_FEATURE_DIM)
    assert tensors["message_features"].dtype == np.float32
    # age=(5-0)/10=0.5；delay=(0-0)/10=0
    assert tensors["message_age"][0, 1] == pytest.approx(0.5)
    assert tensors["message_delay"][0, 1] == pytest.approx(0.0)
    # 冻结特征布局：b 的 local(8) + derived(6)
    expected_b = np.array(
        [1.0, 2.0, 5.0, 2.0, 0.35, 20.0, 4.0, 8.0,   # local
         1.0, 1.0, 0.0, 0.0, 4.0, 0.0],              # derived
        dtype=np.float32)
    np.testing.assert_allclose(tensors["message_features"][0, 1], expected_b)
    assert not tensors["message_features"][0, 0].any()  # padding 行全 0
    # 超过 TTL（未再投递）→ 移出候选；age 特征 clamp 到 1
    tensors = bridge.policy_tensors(12.0, ["a", "b"])
    assert not tensors["candidate_mask"][0, 1]
    assert tensors["message_age"][0, 1] == pytest.approx(1.0)
    # ideal 模式：TTL 不失效、age/delay 恒 0
    ideal = LearnedV2XBridge(config=V2XConfig(
        penetration_rate=1.0, default_latency_ms=0.0,
        latency_jitter_ms=0.0, drop_rate=0.0), mode="ideal")
    _init(ideal, episode_id="ep_ideal")
    ideal.on_step(_step(0.0), {})
    ideal.on_step(_step(5.0), {})
    t = ideal.policy_tensors(12.0, ["a", "b"])
    assert t["candidate_mask"][0, 1]
    assert t["message_age"][0, 1] == 0.0
    assert t["message_delay"][0, 1] == 0.0


def test_nocollab_mode_returns_all_false_mask():
    bridge = LearnedV2XBridge(config=None)  # nocollab
    _init(bridge)
    tensors = bridge.policy_tensors(5.0, ["a", "b"])
    assert tensors["candidate_mask"].shape == (2, 2)
    assert not tensors["candidate_mask"].any()
    assert tensors["message_features"].shape == (2, 2, MSG_FEATURE_DIM)
    assert not tensors["message_features"].any()
    assert tensors["message_age"].shape == (2, 2)
    assert not tensors["message_age"].any()
    assert not tensors["message_delay"].any()
    bridge.on_step(_step(5.0), {})          # 无 hub：安全 no-op
    assert bridge.on_finish(5.0) == {}      # 无 hub：空 summary


def test_penetration_zero_makes_derived_features_invalid():
    cfg = V2XConfig(penetration_rate=0.0, capability_seed=7,
                    default_latency_ms=0.0, drop_rate=0.0)
    bridge = LearnedV2XBridge(config=cfg)
    _init(bridge)
    delivered = []
    bridge._hub.subscribe("SPaT", delivered.append)
    bridge.on_step(_step(0.0), {})
    bridge.on_step(_step(5.0), {})
    spat = [m for m in delivered if m.message_type == "SPaT"]
    assert len(spat) >= 2
    for msg in spat:
        assert msg.payload["vrc_valid"] is False
        assert msg.payload["vrc_derived_features"][0] == 0.0  # connected_count=0
    # 已投递但 vrc_valid=False → 移出候选集
    tensors = bridge.policy_tensors(5.0, ["a", "b"])
    assert not tensors["candidate_mask"].any()


def test_feature_dimensions_frozen():
    assert LOCAL_FEATURE_DIM == VRC_LOCAL_FEATURE_DIM == 8
    assert DERIVED_FEATURE_DIM == VRC_DERIVED_FEATURE_DIM == 6
    assert MSG_FEATURE_DIM == LOCAL_FEATURE_DIM + DERIVED_FEATURE_DIM == 14
