# CoSLight VRC 方案 3 实施计划（Scheme 3 Implementation Plan）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现并验证 CoSLight 车路云协同（VRC）方案 3 的两阶段技术路线：Step A（ideal-delivery 结构验证 + α 扫描）→ Step B（真实 V2X 配置训练与结构门禁），产出唯一候选 Step B checkpoint 与冻结记录，作为后续预注册最终评估（77501–77510，只跑一次）的技术前置。

**Architecture:** 在既有 V17 learned-Top-K 结构上做最小增量：
- actor 编码保持 `use_local_actor_encoder=True`（`encode()` 直接返回逐 agent `obs_embed`，不经 transformer，结构上无跨 agent 旁路）；
- 新增 `msg_encoder`（消息 payload → hidden）与 VRC 候选路径：`target_projection(local_i) · source_projection(msg_j) / √hidden`，候选仅限 `C_i(t)`（delivered ∧ age<TTL ∧ quality>0），`select_collaborators` 支持候选掩码与变长 `k_eff`；
- 新增 learned V2X 桥 `algorithms/v2x/adapters/coslight_learned.py`（独立于 SHADOW 规则桥），发布扩展 SPaT 消息，构建候选掩码/消息特征/新鲜度张量；
- NoCollab = 在 Top-K 聚合前置空候选集（同一 checkpoint，`z^collab` 精确零）；
- 训练与结构门控评估统一 `step_length=0.1`、`ai_frame_interval_seconds=1.0`（spec v1.2 §6.4）。

**Tech Stack:** Python 3.10+，PyTorch（CPU/GPU），NumPy，SUMO（只读，禁止修改 `simulation/sumo/`），pytest，`algorithms/ippo/gate_stats.py`（最终门禁统计复用，本轮只引用结构门禁部分）。

**设计基线:** `docs/superpowers/specs/2026-08-06-coslight-vrc-scheme3-design.md`（v1.2，commit `4bccd82`）+ `docs/superpowers/specs/2026-08-06-vrc-preregistration-design.md`（v1.1，commit `ef0c1ef`）。

**服务器:** `ssh 346-4090`；工作区 `/home/kemove/devdata1/gsb/citypulse-v2x-sim`；分支 `feature/rl`（写计划时 HEAD=`4bccd82`，工作区干净）；Python `/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python`；pytest 从仓库根目录直接运行（已实测 `algorithms/v2x/tests/test_messages.py` 5 passed）。硬约束：**只改 `algorithms/` 与 `docs/superpowers/`；禁止修改 `simulation/sumo/`、backend、frontend、`main` 分支**。

> **已核对的服务器事实（2026-08-06，写计划时实测）**：
> - `controller.py`：`OBS_DIM = MAX_PHASES + 1 + MAX_LANES*LANE_FEATURES`（MAX_PHASES=8, MAX_LANES=32, LANE_FEATURES=6）；`PRESSURE_PRIOR_SCALE=1.0`；`NEW_COLLAB_BIAS_PARAMS`（行 75）；`CHECKPOINT_FORMAT_VERSION=17`（行 116）；`use_local_actor_encoder=True`（行 588），`encode()` 在 True 时直接返回 `obs_embed(observations)`（行 685-687，**完全绕过 transformer**）。
> - `_actor_logits`（行 829-909）：`actor_context=cat(encoded, collaborator_context)`；`collaborator_bias = self.collab_bias(collaborator_context)`（`collab_bias` 首层 Linear 默认初始化含非零 bias，末层 zero-init；**因此“候选为空”时不能只传零 context，必须显式把 collaborator_bias 置零**，否则 NoCollab 数值等价不成立）。
> - `select_collaborators`（行 762-806）：Plackett-Luce 循环 `range(self.top_k)`，`available` 全 True（无候选掩码），无 `k_eff` 处理；`selected_collaborator_context`（行 808-827）对选中消息 gather+mean（无掩码）。
> - `_model.act` 调用点在 `_step_impl`（行 ~3042）的 model 分支（行 3214-3225），kwargs 现仅 `pressure_prior_weights`；联合决策间隔 `JOINT_DECISION_INTERVAL=15.0`（行 92），`_can_issue_joint_signal_decision`（行 2144）首决策不 gate。
> - V2X shadow 钩子在 `controller.py:38-60`（`_v2x_initialize/_v2x_step/_v2x_finish`，从 `algorithms.v2x.adapters.coslight` 导入），`_v2x_step(payload, result)` 在每次 protocol step 末尾调用（行 3343）。
> - checkpoint：`_checkpoint_payload`（行 4421）写入 `"pressure_prior_scale": PRESSURE_PRIOR_SCALE`（常量）；`_load_checkpoint`（行 4618-4645）的 `prior_values` 校验同样比较常量；`_load_model_weights`（行 1413）只容忍 `NEW_COLLAB_BIAS_PARAMS` 缺失。`format_version >= 17 → use_learned_topk_collaboration=True`（行 4718-4720）。
> - `parallel_train.py`：训练 worker `SimulationConfig(step_length=0.05)`（行 243）；`--warm-start` 仅接受 format_version==16（行 657-680）；resume 校验把 `pressure_prior_scale` 与常量比较（行 545-546）；`--save/--checkpoint-dir/--resume/--warm-start` 已存在。
> - `evaluate.py`：`_simulation_config` 硬编码 `step_length=0.05` 且**不设置** `ai_frame_interval_seconds`（session 默认 0.5）；seeds = `range(seed+1, seed+episodes+1)`（要跑 66501-66508 → `--seed 66500 --episodes 8`）；`MODEL_METHODS={"model","stochastic_model"}`。
> - V2X 栈：`V2XMessage` 为 frozen slots dataclass，`sim_time`=生成时刻，**无 `delivered_at`**；hub `_advance` 在 `p.due` 投递并调用 `handler(p.message)`（行 300-306），`_record_delivery` 已记录 delivered_at 但未落进消息对象；`stable_hash01(s)=sha256(s)[:8]/2^64`；`resolve_v2x_enabled` 现用 `f"{capability_seed}|{vehicle_id}"`（缺 `capability` 域标签）；SPaT 必填字段见 `REQUIRED_FIELDS["SPaT"]`，`validate_draft` 只检查必填子集（可加可选字段）。
> - `algorithms/evaluation/preregistration_vrc.py` **尚不存在**（属于预注册 M0 工作流，本计划只做其前置：VRC 评估入口、NoCollab 模式、结构门禁报告脚本）。

---

## 执行顺序强制约束（来自 spec 与代码事实）

1. **阶段 0 全部单测通过前，禁止任何 SUMO 运行**（Phase 1 依赖接口与模型层正确）。
2. **NoCollab 数值等价单测（Task 0.4）必须先于任何门禁报告**：门禁报告使用 Full/NoCollab 对比，若等价性不成立则所有结构门禁无效。
3. **Step A 结构门禁通过前，禁止 Step B 正式训练**（spec §3.2/§5）；Step A 模型不得进入最终门禁。
4. **α 扫描必须在同一批 rollout 张量上离线完成**（spec §4），禁止每个 α 重新 rollout。
5. **训练运行命令只能在实现与 smoke 全部通过之后执行**；“写代码”与“正式产生实验结果”不得混在同一任务。
6. **最终集 `77501–77510` 在本计划内一律不运行**；本计划只跑开发集 `66501–66508`（结构门禁/α 决策）。最终评估是冻结后的独立里程碑。
7. 所有提交在 `feature/rl`；工作区保持干净；不触碰 `simulation/sumo/`、backend、frontend。
8. 代码事实与 spec 冲突时，先按“以代码为准”自审并记录到任务注释；若涉及冻结语义，必须版本化修订 spec 而不是静默改实现。

---

## 文件结构（新增/修改总览）

**新增（`algorithms/` 下）：**
- `v2x/adapters/coslight_learned.py` — learned VRC 桥（独立于 SHADOW 规则桥）：SPaT 扩展发布、`delivered_set(now)`、`policy_tensors(...)`、ideal/real/nocollab 三种模式
- `v2x/tests/test_coslight_learned.py` — 候选集构建、渗透率子集、无连接车辆失效、TTL/冷启动、NoCollab 置空
- `coslight/vrc_gate_report.py` — Step A/Step B 结构门禁报告（读 probe-log npz + checkpoint，离线计算 6+1 项指标，输出 JSON/表格）
- `coslight/vrc_alpha_scan.py` — α 扫描（同一批张量，输出 7 项指标表 + 选 α 结论 + 门禁判定）

**修改：**
- `v2x/messages.py` — `V2XMessage` 增加 `delivered_at: Optional[float] = None`（frozen dataclass 加默认字段，`to_dict()` 输出）
- `v2x/hub.py` — `_advance` 投递时用 `dataclasses.replace(p.message, delivered_at=p.due)` 后再调 handler
- `v2x/entities.py` — capability 域标签：`f"{capability_seed}|capability|{vehicle_id}"`（预注册 4.6）
- `v2x/protocol.py` — `build_spat_draft` 支持可选 `vrc_local_features` / `vrc_valid` payload 字段（不动必填字段）
- `v2x/config.py` — 新增 `v2x_config_from_env(prefix="COSLIGHT_V2X_")`（CLI/env → V2XConfig 单一事实源）
- `coslight/controller.py` — VRC 网络层（msg_encoder、候选掩码、变长 k_eff、NoCollab 精确零）、`act`/`evaluate_actions` 新 kwargs、`CHECKPOINT_FORMAT_VERSION=18`、`NEW_VRC_PARAMS`、`pressure_prior_scale` 运行时值落盘/校验、VRC 钩子与 probe-log
- `coslight/parallel_train.py` — `--step-length`/`--ai-frame-interval`/`--pressure-prior-scale`/`--vrc-mode`/V2X 配置 CLI；worker env 接线；resume/校验参数化
- `coslight/evaluate.py` — `--step-length`/`--ai-frame-interval`/`--vrc-mode`/V2X 配置 CLI/`--vrc-probe-log`/NoCollab 模式
- 测试：`v2x/tests/test_hub.py`、`test_entities.py`、`test_protocol.py`、`test_config.py`、`coslight/test_controller.py`

**运行产物（`algorithms/coslight/runs/vrc/`，非源码，按阶段生成）：**
- `step_a/`（Step A checkpoint、probe-log、结构门禁报告、α 扫描报告）、`step_b/`（Step B checkpoint、结构门禁报告、manifest 草案）、`manifests/`

---

# 阶段 0：接口与模型层改造（纯单元测试，不依赖 SUMO）

## Task 0.1: V2XMessage 增加 delivered_at（Hub 投递时写入）

**Files:**
- Modify: `algorithms/v2x/messages.py`
- Modify: `algorithms/v2x/hub.py`
- Test: `algorithms/v2x/tests/test_messages.py`, `algorithms/v2x/tests/test_hub.py`

- [x] **Step 1: 写失败测试**（`test_hub.py`，仿照既有 `test_advance_delivers_with_latency` 模式；先读该测试确认 publish/advance 用法）

```python
def test_delivered_at_is_written_into_message_on_delivery():
    hub = _hub(default_latency_ms=100.0)
    _init(hub)
    delivered = []
    hub.subscribe("SPaT", lambda msg: delivered.append(msg))
    hub.publish(MessageDraft(
        "SPaT", "demo_1", "cloud", 10.0,
        {"intersection_id": "demo_1", "current_phase": 1, "stage": "GREEN",
         "stage_elapsed": 5.0, "connection_signal_states": [],
         "remaining_time_s": 10.0, "next_stage": 2, "next_stage_start_time": 20.0,
         "schedule_status": "ok"}),
        frame_id="ep1:step:000002")
    hub.advance(10.15)
    assert len(delivered) == 1
    # 100ms 延迟 → 投递时刻 10.1
    assert delivered[0].delivered_at == pytest.approx(10.1, abs=1e-9)
    assert delivered[0].to_dict()["delivered_at"] == pytest.approx(10.1, abs=1e-9)
```

Expected: FAIL（`V2XMessage` 无 `delivered_at` 属性 / dataclass 构造报错）

- [x] **Step 2: 实现**（`messages.py` 的 `V2XMessage` 增加字段；`hub.py` 投递时 replace）

```python
# messages.py V2XMessage：在 correlation_id 之后、payload 之前增加
delivered_at: Optional[float] = None

# to_dict() 增加：
"delivered_at": self.delivered_at,

# hub.py _advance 投递循环（约行 300-306）：
from dataclasses import replace  # 模块顶部
for handler in self._subscribers.get(p.message.message_type, []):
    handler(replace(p.message, delivered_at=p.due))
```

注意：`V2XMessage` 是 frozen slots dataclass，用 `dataclasses.replace`；`_record_delivery` 不动（logger 侧 delivered_at 保留）。

- [x] **Step 3: 运行确认通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/v2x/tests/test_hub.py algorithms/v2x/tests/test_messages.py -q --tb=short
```

Expected: PASS（含既有测试）

- [x] **Step 4: Commit**

```bash
git add algorithms/v2x/messages.py algorithms/v2x/hub.py algorithms/v2x/tests/test_hub.py algorithms/v2x/tests/test_messages.py
git commit -m "feat(v2x): stamp delivered_at onto delivered V2XMessage"
```

### Task 0.1 执行结果

- `fdd84ff` feat(v2x): stamp delivered_at onto delivered V2XMessage（hub 投递时 replace，含单测）。
## Task 0.2: capability 域标签（预注册 4.6 前置）

**Files:**
- Modify: `algorithms/v2x/entities.py`
- Test: `algorithms/v2x/tests/test_entities.py`

- [x] **Step 1: 写失败测试**

```python
def test_capability_hash_namespace_matches_preregistration():
    # 预注册 1.1：v2x_enabled = stable_hash01(f"{capability_seed}|capability|{vehicle_id}") < penetration_rate
    from algorithms.v2x.messages import stable_hash01
    cfg = V2XConfig(penetration_rate=0.5, capability_seed=7)
    assert resolve_v2x_enabled(
        vehicle_id="veh_1", vehicle_class="passenger",
        explicit=None, type_v2x=None, config=cfg) == (
        stable_hash01("7|capability|veh_1") < 0.5)
    # 旧命名空间必须不再影响结果（域分离）
    assert stable_hash01("7|veh_1") != stable_hash01("7|capability|veh_1")
```

Expected: FAIL（现实现用 `f"{capability_seed}|{vehicle_id}"`）

- [x] **Step 2: 实现**（`entities.py` `resolve_v2x_enabled` 唯一一行）

```python
score = stable_hash01(f"{config.capability_seed}|capability|{vehicle_id}")
```

- [x] **Step 3: 运行确认通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/v2x/tests/test_entities.py -q --tb=short
```

Expected: PASS（含既有测试）

- [x] **Step 4: Commit**

```bash
git add algorithms/v2x/entities.py algorithms/v2x/tests/test_entities.py
git commit -m "fix(v2x): add capability domain label to penetration hash"
```

### Task 0.2 执行结果

- `b978540` fix(v2x): add capability domain label to penetration hash（capability 域标签，与预注册 4.6 一致）。
## Task 0.3: SPaT payload 扩展（本地特征 + 车辆派生特征 + valid 标志）

**Files:**
- Modify: `algorithms/v2x/protocol.py`
- Test: `algorithms/v2x/tests/test_protocol.py`

设计（冻结为代码 + 单测，manifest 记录 schema）：
- `build_spat_draft` 增加可选 kwargs：`vrc_local_features: Optional[Sequence[float]] = None`、`vrc_derived_features: Optional[Sequence[float]] = None`、`vrc_valid: bool = True`；非 None 时写入 payload。
- 冻结字段名：`"vrc_local_features"`（相位 one-hot + stage_elapsed + 受控进口车道汇总特征，长度 = `VRC_LOCAL_FEATURE_DIM`）、`"vrc_derived_features"`（连接车辆派生特征，长度 = `VRC_DERIVED_FEATURE_DIM`）、`"vrc_valid"`。
- 在 `protocol.py` 顶部定义常量 `VRC_LOCAL_FEATURE_DIM`、`VRC_DERIVED_FEATURE_DIM`（具体数值由 Task 1.1 的 learned 桥冻结；先定义为 `LOCAL=8`、`DERIVED=6`，Task 1.1 若调整须改这里并版本化记录）。

- [x] **Step 1: 写失败测试**

```python
def test_build_spat_draft_accepts_vrc_extension():
    draft = build_spat_draft(
        "demo_1", _min_state(), _phases_meta(), sim_time=5.0,
        vrc_local_features=[0.0] * 8,
        vrc_derived_features=[0.0] * 6,
        vrc_valid=True)
    assert draft.payload["vrc_local_features"] == [0.0] * 8
    assert draft.payload["vrc_derived_features"] == [0.0] * 6
    assert draft.payload["vrc_valid"] is True
    # 必填字段仍然齐全 → validate_draft 通过
    validate_draft(draft)

def test_build_spat_draft_without_extension_keeps_legacy_payload():
    draft = build_spat_draft("demo_1", _min_state(), _phases_meta(), sim_time=5.0)
    assert "vrc_local_features" not in draft.payload
```

（`_min_state`/`_phases_meta` 参照 test_protocol.py 既有 SPaT 测试的 fixture；先读该文件照抄。）

Expected: FAIL（`build_spat_draft` 不接受新 kwargs / payload 无新字段）

- [x] **Step 2: 实现**（`protocol.py`：签名加 kwargs，payload 条件写入）

```python
def build_spat_draft(intersection_id, state, phases_meta, *, sim_time,
                     vrc_local_features=None, vrc_derived_features=None,
                     vrc_valid=True):
    # ... 既有逻辑不变 ...
    payload = {"intersection_id": ..., "current_phase": ..., ...}
    if vrc_local_features is not None:
        payload["vrc_local_features"] = list(vrc_local_features)
    if vrc_derived_features is not None:
        payload["vrc_derived_features"] = list(vrc_derived_features)
    payload["vrc_valid"] = bool(vrc_valid)
    return MessageDraft("SPaT", intersection_id, "cloud", sim_time, payload)
```

- [x] **Step 3: 运行确认通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/v2x/tests/test_protocol.py -q --tb=short
```

Expected: PASS（含既有测试）

- [x] **Step 4: Commit**

```bash
git add algorithms/v2x/protocol.py algorithms/v2x/tests/test_protocol.py
git commit -m "feat(v2x): extend SPaT payload with vrc local/derived features"
```

### Task 0.3 执行结果

- `77fd7b9` feat(v2x): extend SPaT payload with vrc local/derived features（本地特征 + 车辆派生特征 + valid 标志，含单测）。
## Task 0.4: CoSLightNetwork VRC 结构（msg_encoder、候选掩码、变长 k_eff、NoCollab 精确零）

**Files:**
- Modify: `algorithms/coslight/controller.py`
- Test: `algorithms/coslight/test_controller.py`

本任务是模型层核心改造，拆成 0.4a（网络/前向）与 0.4b（checkpoint/α 参数化）。

### Task 0.4a: 网络层

**Step 1: 写失败测试**（在 `test_controller.py` 追加；直接手工构造 `CoSLightNetwork`，参照既有网络级测试）

```python
def test_vrc_candidate_mask_and_k_eff_aggregation():
    net = CoSLightNetwork(num_agents=3, obs_dim=8, act_dim=4, top_k=2)
    obs = torch.randn(1, 3, 8)
    encoded = net.encode(obs)
    # 手工消息特征：agent j 的消息（payload 4 维 + age/delay 2 维 → msg_encoder 输入 6 维）
    msg_feat = torch.randn(1, 3, 3, 4)
    age = torch.rand(1, 3, 3)
    delay = torch.rand(1, 3, 3)
    # 候选：agent 0 可看 {1}（k_eff=1），agent 1 可看 {0,2}（k_eff=2），agent 2 可看 {}（k_eff=0）
    mask = torch.tensor([[[False, True, False],
                          [True, False, True],
                          [False, False, False]]]).bool()
    logits = net.vrc_collaboration_logits(encoded, msg_feat, age, delay, mask)
    assert logits.shape == (1, 3, 3)
    assert bool(torch.all(logits[..., ~mask] <= -1e7))  # 非候选被 mask 掉
    collaborators, lp, ent = net.select_collaborators(logits, deterministic=True, candidate_mask=mask)
    assert collaborators[0, 0].tolist() == [1, -1]      # k_eff=1 → 第二槽 padding
    assert collaborators[0, 1].tolist() == [0, 2] or collaborators[0, 1].tolist() == [2, 0]
    assert collaborators[0, 2].tolist() == [-1, -1]     # k_eff=0 → 全 padding
    ctx = net.selected_collaborator_context(encoded, collaborators, msg_feat, age, delay)
    # agent 2 无候选 → context 精确零
    assert torch.allclose(ctx[0, 2], torch.zeros(net.hidden), atol=1e-6)

def test_vrc_nocollab_is_exact_zero_collab():
    net = CoSLightNetwork(num_agents=3, obs_dim=8, act_dim=4, top_k=2)
    obs = torch.randn(1, 3, 8)
    msg_feat = torch.randn(1, 3, 3, 4)
    age = torch.rand(1, 3, 3)
    delay = torch.rand(1, 3, 3)
    mask_empty = torch.zeros(1, 3, 3, dtype=torch.bool)
    out_nocollab = net.act(obs, [4, 4, 4], deterministic=True,
                           action_masks=torch.ones(1, 3, 4, dtype=torch.bool),
                           phase_features=None,
                           candidate_mask=mask_empty,
                           message_features=msg_feat, message_age=age, message_delay=delay)
    out_local = net.act(obs, [4, 4, 4], deterministic=True,
                        action_masks=torch.ones(1, 3, 4, dtype=torch.bool),
                        phase_features=None)   # candidate_mask=None → 视为 C=∅
    # NoCollab（显式空 mask）与“仅自身输入”（None 默认空）逐元素相等（容差 1e-6）
    assert torch.allclose(out_nocollab.action_logits, out_local.action_logits, atol=1e-6)
    assert torch.allclose(out_nocollab.actions, out_local.actions)
```

Expected: FAIL（`vrc_collaboration_logits` 不存在；`act` 不接受新 kwargs；`select_collaborators` 无 `candidate_mask`）

**Step 2: 实现**（`controller.py` `CoSLightNetwork`）

```python
# __init__ 增加（放在 collab_bias 之后）：
self.msg_encoder = nn.Sequential(
    nn.Linear(MSG_FEATURE_DIM + 2, hidden),   # payload + age_norm + delay_norm
    nn.ReLU(),
)
# 模块级常量：
MSG_FEATURE_DIM = 8   # = VRC_LOCAL_FEATURE_DIM + VRC_DERIVED_FEATURE_DIM（Task 0.3）
VRC_TTL_DEFAULT = 10.0

# 新方法：
def vrc_collaboration_logits(self, encoded, message_features, message_age, message_delay, candidate_mask):
    # message_features: [b,a,a,MSG_FEATURE_DIM]；age/delay: [b,a,a]
    padded = torch.cat((
        message_features,
        message_age.unsqueeze(-1),
        message_delay.unsqueeze(-1),
    ), dim=-1)                                     # [b,a,a,MSG_FEATURE_DIM+2]
    msg_repr = self.msg_encoder(padded)            # [b,a,a,hidden]
    msg_repr = msg_repr * candidate_mask.unsqueeze(-1).to(msg_repr.dtype)
    target = self.target_projection(encoded).unsqueeze(2)         # [b,a,1,h]
    source = self.source_projection(msg_repr)                     # [b,a,a,h]
    scores = torch.matmul(target, source.transpose(-1, -2)).squeeze(2) / math.sqrt(float(self.hidden))
    return scores.masked_fill(~candidate_mask, -1e8)

# select_collaborators 增加 candidate_mask 参数与变长 k_eff：
def select_collaborators(self, logits, deterministic=False, selections=None, candidate_mask=None):
    if candidate_mask is None:
        candidate_mask = torch.ones_like(logits, dtype=torch.bool)
    batch, agents, candidates = logits.shape
    k_eff = candidate_mask.sum(dim=-1)             # [b,a]
    max_k = int(k_eff.max().item())
    available = candidate_mask.clone()
    chosen = []
    total_log_prob = torch.zeros(batch, agents, device=logits.device)
    total_entropy = torch.zeros(batch, agents, device=logits.device)
    for idx in range(max(max_k, 0)):
        # k_eff 已耗尽的 agent 行给均匀分布（数值安全；其结果会被 -1 替换，不进入 log_prob/entropy）
        safe_logits = logits.masked_fill(~available, -1e8)
        exhausted = ~available.any(dim=-1, keepdim=True)
        safe_logits = torch.where(exhausted, torch.zeros_like(safe_logits), safe_logits)
        distribution = torch.distributions.Categorical(logits=safe_logits)
        if selections is not None:
            selected = selections[..., idx]
            real = (selected != -1) & (k_eff > idx)
            picked = selected.clamp(min=0)
            if real.any():
                ok = torch.gather(available, -1, picked.unsqueeze(-1)).squeeze(-1)
                if bool((~ok & real).any()):
                    raise ValueError("stored collaborator sequence is inconsistent")
            chosen.append(selected)
            total_log_prob = total_log_prob + torch.where(real, distribution.log_prob(picked), torch.zeros_like(total_log_prob))
            total_entropy = total_entropy + torch.where(real, distribution.entropy(), torch.zeros_like(total_entropy))
            scattered = available.scatter(-1, picked.unsqueeze(-1), False)
            available = torch.where(real.unsqueeze(-1), scattered, available)
        else:
            selected = torch.argmax(distribution.probs, dim=-1) if deterministic else distribution.sample()
            pad = ~(k_eff > idx)
            selected = torch.where(pad, torch.full_like(selected, -1), selected)
            chosen.append(selected)
            total_log_prob = total_log_prob + torch.where(pad, torch.zeros_like(total_log_prob), distribution.log_prob(selected))
            total_entropy = total_entropy + torch.where(pad, torch.zeros_like(total_entropy), distribution.entropy())
            scattered = available.scatter(-1, selected.clamp(min=0).unsqueeze(-1), False)
            available = torch.where((~pad).unsqueeze(-1), scattered, available)
    eff = k_eff.clamp(min=1).to(total_entropy.dtype)
    return torch.stack(chosen, dim=-1), total_log_prob, total_entropy / eff

# selected_collaborator_context 增加 VRC 分支：
def selected_collaborator_context(self, encoded, collaborators, message_features=None,
                                  message_age=None, message_delay=None):
    batch, agents, hidden = encoded.shape
    if message_features is None:                    # legacy：context_projection(encoded)
        messages = self.context_projection(encoded)
        gathered = torch.gather(messages.unsqueeze(1).expand(-1, agents, -1, -1), 2,
                                collaborators.long().unsqueeze(-1).expand(-1, -1, -1, hidden))
        return gathered.mean(dim=2)
    padded = torch.cat((message_features, message_age.unsqueeze(-1), message_delay.unsqueeze(-1)), dim=-1)
    msg_repr = self.context_projection(self.msg_encoder(padded))     # [b,a,a,h]
    valid = (collaborators != -1).unsqueeze(-1).to(msg_repr.dtype)   # [b,a,K,1]
    gathered = torch.gather(msg_repr.unsqueeze(1).expand(-1, agents, -1, -1), 2,
                            collaborators.clamp(min=0).long().unsqueeze(-1).expand(-1, -1, -1, hidden))
    numerator = (gathered * valid).sum(dim=2)
    denom = valid.sum(dim=2).clamp(min=1.0)
    ctx = numerator / denom
    empty = (valid.sum(dim=2) == 0)                 # [b,a,1]
    return torch.where(empty, torch.zeros_like(ctx), ctx)

# _actor_logits 的 collaborator_bias 段改为（NoCollab/候选为空 → 精确零）：
valid_rows = (collaborators >= 0).any(dim=-1).unsqueeze(-1).to(collaborator_context.dtype)  # [b,a,1]
collaborator_bias = self.collab_bias(collaborator_context) * valid_rows

# act()/evaluate_actions() 增加 VRC 分支（放在 use_learned_topk_collaboration 分支前）：
# 语义：candidate_mask=None 表示“无消息可用”= C_i(t)=∅（与 NoCollab 一致，z^collab 精确零）；
# 控制器路径总是显式传真实 tensors（Task 1.2），None 只出现在测试/探针中。
elif self.use_vrc_collaboration:
    if candidate_mask is None:
        candidate_mask = torch.zeros(encoded.shape[0], self.num_agents, self.num_agents, dtype=torch.bool, device=encoded.device)
        message_features = torch.zeros(encoded.shape[0], self.num_agents, self.num_agents, MSG_FEATURE_DIM, device=encoded.device)
        message_age = torch.zeros_like(candidate_mask, dtype=encoded.dtype)
        message_delay = torch.zeros_like(candidate_mask, dtype=encoded.dtype)
    else:
        candidate_mask = candidate_mask.to(device=encoded.device, dtype=torch.bool)
        if message_features is None:
            message_features = torch.zeros(encoded.shape[0], self.num_agents, self.num_agents, MSG_FEATURE_DIM, device=encoded.device)
            message_age = torch.zeros_like(candidate_mask, dtype=encoded.dtype)
            message_delay = torch.zeros_like(candidate_mask, dtype=encoded.dtype)
    collaboration_logits = self.vrc_collaboration_logits(encoded, message_features, message_age, message_delay, candidate_mask)
    collaborators, collaborator_log_probs, collaborator_entropy = self.select_collaborators(
        collaboration_logits, deterministic=deterministic, selections=selections if <evaluate_actions> else None,
        candidate_mask=candidate_mask)
    collaborator_context = self.selected_collaborator_context(encoded, collaborators, message_features, message_age, message_delay)
# 对应地把 collaborator_context 传入 _actor_logits（VRC 分支不再走 None 再内部 gather）

# __init__ 增加 self.use_vrc_collaboration = False；actor_parameters() 加入 self.msg_encoder
```

说明（实现者必读）：
- `act()` 签名增加 `candidate_mask/message_features/message_age/message_delay`（默认 None）；`evaluate_actions` 同样增加，并把 `selections=selections` 传给 `select_collaborators`（含 -1 padding 语义）。
- `_actor_logits` 的 VRC 路径必须直接传 `collaborator_context`（不再走“None → 内部 gather encoded”），且 `collaborator_bias` 按 `valid_rows` 置零。
- `PolicyOutput` 不需要新增字段（-1 即 mask）。
- `MSG_FEATURE_DIM` 与 Task 0.3 的 `VRC_LOCAL_FEATURE_DIM + VRC_DERIVED_FEATURE_DIM` 必须一致（写一个跨模块断言测试）。

**Step 3: 运行确认通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/coslight/test_controller.py -q --tb=short
```

Expected: PASS（含既有全部测试；新增 2 个 VRC 测试）

**Step 4: Commit**

```bash
git add algorithms/coslight/controller.py algorithms/coslight/test_controller.py
git commit -m "feat(coslight): vrc network - msg encoder, candidate mask, variable k_eff, exact-zero NoCollab"
```

### Task 0.4b: checkpoint format 18 + α 运行时值 + warm-start 容忍

**Step 1: 写失败测试**

```python
def test_checkpoint_v18_roundtrip_preserves_actual_pressure_scale(monkeypatch, tmp_path):
    monkeypatch.setenv("COSLIGHT_MODE", "train")
    monkeypatch.setenv("COSLIGHT_TOP_K", "1")
    monkeypatch.setenv("COSLIGHT_CHECKPOINT_DIR", str(tmp_path / "ckpts"))
    coslight.initialize(_metadata())
    coslight._model.pressure_prior_scale = 0.3
    checkpoint = tmp_path / "vrc.pt"
    coslight._save_checkpoint(checkpoint)
    assert coslight.load_checkpoint_metadata(checkpoint)["training_config"]["pressure_prior_scale"] == 0.3
    coslight._reset_runtime_state()
    monkeypatch.setenv("COSLIGHT_RESUME_PATH", str(checkpoint))
    coslight.initialize(_metadata())
    assert coslight._model.pressure_prior_scale == pytest.approx(0.3)
    assert coslight._model.use_vrc_collaboration is True

def test_warm_start_v17_tolerates_missing_msg_encoder(monkeypatch):
    monkeypatch.setenv("COSLIGHT_MODE", "train")
    monkeypatch.setenv("COSLIGHT_TOP_K", "1")
    coslight.initialize(_metadata())
    coslight._model.use_vrc_collaboration = False
    # 去掉新参数后模拟 V17 风格 state_dict；加载必须通过且 msg_encoder 保留构造初始值
    state = dict(coslight._model.state_dict())
    for key in list(state):
        if key.startswith("msg_encoder."):
            del state[key]
    coslight._reset_runtime_state()
    coslight.initialize(_metadata())
    coslight._load_model_weights(state)   # 不应抛错
    assert hasattr(coslight._model, "msg_encoder")
```

Expected: FAIL（`use_vrc_collaboration` 不存在；`_checkpoint_payload` 写常量 α；`_load_model_weights` 对缺失 `msg_encoder.*` 抛错）

**Step 2: 实现**（`controller.py`）

```python
CHECKPOINT_FORMAT_VERSION = 18
NEW_VRC_PARAMS = NEW_COLLAB_BIAS_PARAMS | frozenset({
    "msg_encoder.0.weight", "msg_encoder.0.bias",
})

# _load_model_weights：
missing = set(incompatible.missing_keys) - NEW_VRC_PARAMS

# _load_checkpoint（format_version >= 18 的分支）：
_model.use_vrc_collaboration = format_version >= 18
# use_learned_topk_collaboration 仍 = format_version >= 17（VRC 是 V17 的扩展分支）

# _checkpoint_payload training_config：
"pressure_prior_scale": _model.pressure_prior_scale,   # 运行时值，不再是常量

# _load_checkpoint 中 format_version >= 18 的 pressure_prior_scale 处理顺序（必须先加载后校验）：
#   1) 在 prior_values 校验之前执行：
#        _model.pressure_prior_scale = float(training_config.get("pressure_prior_scale", PRESSURE_PRIOR_SCALE))
#   2) prior_values 校验中 pressure_prior_scale 一项跳过常量比较（format>=18），
#      因为评估侧 α 来自 checkpoint 本身；resume 侧由 parallel_train 校验“请求 --pressure-prior-scale == checkpoint 值”。
#   3) format < 18 保持原逻辑（与 PRESSURE_PRIOR_SCALE 常量比较）。

# model_config 增加（不参与严格相等比较）：
"message_feature_dim": MSG_FEATURE_DIM,
```

**Step 3: 运行确认通过**（同上命令，含 0.4a 全部测试）

**Step 4: Commit**

```bash
git add algorithms/coslight/controller.py algorithms/coslight/test_controller.py
git commit -m "feat(coslight): checkpoint v18 - vrc flag, runtime pressure scale, msg_encoder warm-start"
```

## Task 0.5: 训练/评估 CLI 参数化（step、ai_frame、α、V2X 配置）

**Files:**
- Modify: `algorithms/coslight/parallel_train.py`
- Modify: `algorithms/coslight/evaluate.py`
- Modify: `algorithms/v2x/config.py`
- Test: `algorithms/v2x/tests/test_config.py`

**Step 1: 写失败测试**（`test_config.py`）

```python
def test_v2x_config_from_env_matches_preregistration_defaults():
    os.environ.update({
        "COSLIGHT_V2X_PENETRATION": "0.6",
        "COSLIGHT_V2X_CAPABILITY_SEED": "123",
        "COSLIGHT_V2X_NETWORK_SEED": "123",
        "COSLIGHT_V2X_DEFAULT_LATENCY_MS": "100",
        "COSLIGHT_V2X_LATENCY_JITTER_MS": "50",
        "COSLIGHT_V2X_DROP_RATE": "0.05",
        "COSLIGHT_V2X_SPAT_INTERVAL_S": "5",
    })
    cfg = v2x_config_from_env()
    assert cfg.penetration_rate == 0.6
    assert cfg.capability_seed == 123 and cfg.network_seed == 123
    assert cfg.default_latency_ms == 100.0
    assert cfg.latency_jitter_ms == 50.0
    assert cfg.drop_rate == 0.05
    assert cfg.spat_interval_s == 5.0
```

Expected: FAIL（`v2x_config_from_env` 不存在）

**Step 2: 实现**

```python
# algorithms/v2x/config.py
def v2x_config_from_env(prefix: str = "COSLIGHT_V2X_") -> V2XConfig:
    env = os.environ
    def f(name: str, default):
        raw = env.get(prefix + name)
        return default if raw is None or raw == "" else type(default)(raw)
    return V2XConfig(
        penetration_rate=f("PENETRATION", 1.0),
        capability_seed=f("CAPABILITY_SEED", 0),
        network_seed=f("NETWORK_SEED", 0),
        default_latency_ms=f("DEFAULT_LATENCY_MS", 20.0),
        uplink_latency_ms=f("UPLINK_LATENCY_MS", None),
        downlink_latency_ms=f("DOWNLINK_LATENCY_MS", None),
        latency_jitter_ms=f("LATENCY_JITTER_MS", 0.0),
        drop_rate=f("DROP_RATE", 0.0),
        bsm_interval_s=f("BSM_INTERVAL_S", 5.0),
        intent_interval_s=f("INTENT_INTERVAL_S", 5.0),
        spat_interval_s=f("SPAT_INTERVAL_S", 5.0),
        rsm_interval_s=f("RSM_INTERVAL_S", 5.0),
    )
```

`parallel_train.py`：
- 新增参数：`--step-length`（float，default 0.05）、`--ai-frame-interval`（float，default 1.0）、`--pressure-prior-scale`（float，default 1.0，choices 不限制）、`--vrc-mode`（choices `off/ideal/real/nocollab`，default `off`）、`--v2x-penetration`、`--v2x-capability-seed`、`--v2x-network-seed`、`--v2x-default-latency-ms`、`--v2x-latency-jitter-ms`、`--v2x-drop-rate`、`--v2x-interval-s`、`--vrc-ttl-s`（default 10.0）。
- `_run_sumo_worker` 的 `SimulationConfig(step_length=float(request["step_length"]), ai_frame_interval_seconds=float(request["ai_frame_interval"]))`，并把 `COSLIGHT_PRESSURE_PRIOR_SCALE`/`COSLIGHT_VRC_MODE`/V2X env 写进 worker env（从 request 透传）。
- 主进程：`controller.initialize(...)` 后 `controller._model.pressure_prior_scale = args.pressure_prior_scale`；resume/校验中 `pressure_prior_scale` 的比较改为“与运行时 `controller._model.pressure_prior_scale` 比较”（format>=18 时）。
- `controller.initialize` 读取 `COSLIGHT_PRESSURE_PRIOR_SCALE`（存在则设置 `_model.pressure_prior_scale`），供 worker 进程一致。

`evaluate.py`：
- `_simulation_config` 增加 `step_length` 与 `ai_frame_interval_seconds` 参数（默认 0.05/1.0），`--step-length`/`--ai-frame-interval` 透传。
- 新增 `--vrc-mode {off,ideal,real,nocollab}`（default off）、`--vrc-probe-log PATH`、V2X 配置 CLI（同 parallel_train）、`--vrc-ttl-s`。
- `_run_evaluation` 按 `--vrc-mode` 设置 `COSLIGHT_VRC_MODE`/V2X env/`COSLIGHT_VRC_PROBE_LOG`/`COSLIGHT_VRC_TTL`；`nocollab` 时设置 `COSLIGHT_VRC_NOCOLLAB=1`（不启动 hub、不消耗通信种子）。

**Step 3: 运行确认通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/v2x/tests/test_config.py -q --tb=short
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.evaluate --help | grep -E 'vrc|step-length|ai-frame' 
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.parallel_train --help | grep -E 'vrc|step-length|ai-frame|pressure'
```

Expected: PASS；help 输出含新参数

**Step 4: Commit**

```bash
git add algorithms/coslight/parallel_train.py algorithms/coslight/evaluate.py algorithms/v2x/config.py algorithms/v2x/tests/test_config.py
git commit -m "feat(coslight): parameterize step/ai-frame/pressure-scale and V2X config entry"
```

**阶段 0 出口检查：** 全部单测通过；`git status` 干净；`controller.py` 的 `CHECKPOINT_FORMAT_VERSION=18`、`use_vrc_collaboration` 就位。

---

# 阶段 1：learned 桥 + Step A（ideal-delivery 结构验证）

## Task 1.1: learned V2X 桥 `coslight_learned.py`

**Files:**
- Create: `algorithms/v2x/adapters/coslight_learned.py`
- Test: `algorithms/v2x/tests/test_coslight_learned.py`

设计（冻结语义）：
- 生命周期与 SHADOW 桥一致：`on_initialize(payload, run_id, episode_id, scenario, initial_sim_time)` / `on_step(payload, actions)` / `on_finish(final_sim_time)`；但**不含规则引擎**（不导入 `collab/engine.py` 等）。
- 消息生成复用 `hub.ingest_step` + `resolve_v2x_enabled` + `build_*_draft` + `hub.should_send/mark_sent`（与 `coslight.py` 同款四类消息 BSM/INTENT/SPaT/RSM，保持冻结通信配置的完整随机流）；SPaT 用 Task 0.3 的扩展 kwargs。
- 本地特征提取：对每个受控路口 `j`，从 `payload["intersections"][j]` 提取固定长度 `VRC_LOCAL_FEATURE_DIM` 向量（相位 one-hot + stage_elapsed + 受控进口车道 vehicle_count/halting/occupancy/queue_length_m/mean_speed/waiting_time 汇总），冻结为模块常量与单测。
- 车辆派生特征：`VRC_DERIVED_FEATURE_DIM` 向量，只统计 `next_signal.intersection_id == j` 的**已连接车辆**（capability_seed 采样）——车道计数/队列/占用/速度/等待的汇总；`connected_count == 0` → `vrc_valid=False`。
- `policy_tensors(simulation_time, tls_order)` → `{"candidate_mask": np.ndarray[20,20] bool, "message_features": np.ndarray[20,20,MSG_FEATURE_DIM] float32, "message_age": np.ndarray[20,20] float32, "message_delay": np.ndarray[20,20] float32}`：
  - `candidate_mask[i,j] = j ∈ C_i(t)`：`j≠i` 且最近一条 SPaT 已投递（`delivered_at` 非 None）且 `age = now − delivered_at < TTL` 且 payload `vrc_valid`；
  - `message_features[i,j]` = 最近投递 SPaT 的 `vrc_local_features + vrc_derived_features`（padding 行 0）；
  - `message_age[i,j] = clamp(age/TTL, 0, 1)`；`message_delay[i,j] = clamp((delivered_at − sim_time)/TTL, 0, 1)`（`sim_time` 为生成时刻，即 `V2XMessage.sim_time`）。
  - 模式：`ideal` → V2XConfig(penetration=1.0, default_latency=0, jitter=0, drop=0)，TTL 不失效（age 恒 0）；`real` → 冻结配置；`nocollab` → `candidate_mask` 全 False（且不启动 hub）。
- `NoCollab` 在桥层即不启动 hub（`on_initialize` 里 `config=None → hub=None`），`policy_tensors` 返回全 False mask 与零张量。

- [x] **Step 1: 写失败测试**（`test_coslight_learned.py`，纯桥级，不依赖 SUMO）

```python
def test_policy_tensors_candidate_set_filters_by_delivered_age_valid():
    bridge = LearnedV2XBridge(config=V2XConfig(penetration_rate=1.0, default_latency_ms=0.0, drop_rate=0.0))
    # on_initialize 构造两个路口 a/b；on_step 发布扩展 SPaT；advance 到决策时刻
    # 断言：未投递（cold start）→ C=∅；投递后（age<TTL）→ C 含对方；age≥TTL → 移除

def test_nocollab_mode_returns_all_false_mask():
    bridge = LearnedV2XBridge(config=None)  # nocollab
    tensors = bridge.policy_tensors(5.0, ["a", "b"])
    assert not tensors["candidate_mask"].any()
    assert tensors["message_age"].shape == (2, 2)

def test_penetration_zero_makes_derived_features_invalid():
    cfg = V2XConfig(penetration_rate=0.0, capability_seed=7)
    bridge = LearnedV2XBridge(config=cfg)
    # on_step 中无连接车辆 → vrc_valid=False → 该路口移出候选集
```

Expected: FAIL（`LearnedV2XBridge` 不存在）

- [x] **Step 2: 实现**（如上设计；`test_coslight_learned.py` 的桥级 fixture 用最小 `payload`：`episode_id/vehicle_types/intersections/lanes/vehicles`）

- [x] **Step 3: 运行确认通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/v2x/tests/test_coslight_learned.py -q --tb=short
```

Expected: PASS

- [x] **Step 4: Commit**

```bash
git add algorithms/v2x/adapters/coslight_learned.py algorithms/v2x/tests/test_coslight_learned.py
git commit -m "feat(v2x): learned VRC bridge with delivered-set policy tensors"
```

### Task 1.1 执行结果

- `0abf024` feat(v2x): learned VRC bridge with delivered-set policy tensors（桥级单测通过）。
## Task 1.2: 控制器接线（VRC 钩子 + act kwargs 注入 + probe-log）

**Files:**
- Modify: `algorithms/coslight/controller.py`
- Test: `algorithms/coslight/test_controller.py`

设计：
- `controller.py` 新增 `_vrc_*` 钩子（仿 `_v2x_*`，从 `algorithms.v2x.adapters.coslight_learned` 导入）：`_vrc_initialize(payload)`、`_vrc_step(payload, actions)`、`_vrc_finish(payload)`、`_vrc_policy_tensors(simulation_time)`、`_vrc_policy_kwargs(simulation_time)`。由 `COSLIGHT_VRC_MODE != off` 启用；`nocollab` 模式桥不启动 hub。
- `_vrc_policy_kwargs(simulation_time)` 是“桥 tensors → act kwargs”的纯转换助手（可单测）：`_vrc_enabled=False → {}`；否则调用 `_vrc_policy_tensors` 并 `unsqueeze(0)` 转 torch。
- 在 `_step_impl` 的 model 分支（`_model.act` 调用前）注入 `policy_kwargs.update(_vrc_policy_kwargs(simulation_time))`：

```python
policy_kwargs = {}
if _vrc_enabled:
    tensors = _vrc_policy_tensors(simulation_time)
    policy_kwargs.update(
        candidate_mask=torch.from_numpy(tensors["candidate_mask"]).unsqueeze(0),
        message_features=torch.from_numpy(tensors["message_features"]).unsqueeze(0),
        message_age=torch.from_numpy(tensors["message_age"]).unsqueeze(0),
        message_delay=torch.from_numpy(tensors["message_delay"]).unsqueeze(0),
    )
```

- probe-log：`COSLIGHT_VRC_PROBE_LOG` 存在时，在每次 model 决策把 `{"simulation_time", "observations", "valid_counts", "action_masks", "phase_features", "candidate_mask", "message_features", "message_age", "message_delay", "actions"}` 以 npz 追加/收集，episode 结束写盘（文件为每 seed 独立 `probe_log_<seed>.npz`；实现用内存列表收集，避免频繁 IO）。
- `initialize(payload)` 读取 `COSLIGHT_VRC_MODE`/`COSLIGHT_VRC_TTL`/`COSLIGHT_VRC_PROBE_LOG`/`COSLIGHT_PRESSURE_PRIOR_SCALE`。

- [x] **Step 1: 写失败测试**（monkeypatch 桥返回固定 tensors，断言 `_model.act` 收到 kwargs）

```python
def test_vrc_policy_kwargs_builds_tensors_from_bridge(monkeypatch):
    coslight.initialize(_metadata())          # 2 agent（a/b）
    coslight._vrc_enabled = True
    fake = {
        "candidate_mask": np.array([[False, True], [True, False]], dtype=bool),
        "message_features": np.zeros((2, 2, MSG_FEATURE_DIM), dtype=np.float32),
        "message_age": np.zeros((2, 2), dtype=np.float32),
        "message_delay": np.zeros((2, 2), dtype=np.float32),
    }
    monkeypatch.setattr(coslight, "_vrc_policy_tensors", lambda t: fake)
    kwargs = coslight._vrc_policy_kwargs(5.0)
    assert kwargs["candidate_mask"].shape == (1, 2, 2)
    assert kwargs["message_features"].shape == (1, 2, 2, MSG_FEATURE_DIM)
    assert kwargs["candidate_mask"].dtype == torch.bool

def test_vrc_disabled_returns_empty_kwargs(monkeypatch):
    coslight.initialize(_metadata())
    coslight._vrc_enabled = False
    assert coslight._vrc_policy_kwargs(5.0) == {}
```

Expected: FAIL（`_vrc_policy_kwargs` 不存在）

- [x] **Step 2: 实现**（如上设计）

- [x] **Step 3: 运行确认通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/coslight/test_controller.py -q --tb=short
```

Expected: PASS

- [x] **Step 4: Commit**

```bash
git add algorithms/coslight/controller.py algorithms/coslight/test_controller.py
git commit -m "feat(coslight): wire VRC bridge tensors into model act + probe log"
```

### Task 1.2 执行结果

- `02f3040` feat(coslight): wire VRC bridge tensors into model act + probe log；配套 `5c2531b`（checkpoint v18）/`c5d48a7`（VRC network 结构）/`37a609f`（CLI 参数化）/`d5bcd49`/`8d08e05`/`f0ca48f`。
## Task 1.3: Step A 结构门禁报告脚本 + 开发集运行

**Files:**
- Create: `algorithms/coslight/vrc_gate_report.py`
- Test: `algorithms/coslight/test_vrc_gate.py`（新增；纯函数级：给定伪造 tensors/checkpoint 输出门禁表）

设计（spec §5，6 项 + 诊断）：
- 输入：`--checkpoint`、`--probe-log <dir>`（每 seed npz）、`--alpha`（可多个）、`--nocollab-probe-log`（可选，否则在同一 npz 内用“空 mask 重算”模拟 NoCollab）、`--output report.json`。
- 对每个 seed、每个决策时刻，离线重算：
  - Full logits：真实 candidate_mask；
  - NoCollab logits：全 False mask（同 checkpoint）；
  - local-only logits：`pressure_prior_scale=0` 且空 mask；
  - `argmax_flip = mean(1[argmax_Full != argmax_NoCollab])`；
  - `mean_kl(π_Full ‖ π_NoCollab)`；
  - `illegal_action_rate = mean(1[argmax ∉ action_masks])`；
  - `selection_nonlocal` / `selection_self` / `probe_topk_churn`（复用 `_probe_policy` 语义，按 VRC 候选集）；
  - `collab_logits_magnitude_ratio`、`top1_top2_margin`（诊断）。
- 门禁判定（spec §5 表）：全部在 `66501-66508` 聚合。
- 输出 JSON：每指标值 + PASS/FAIL + 总体 Step A PASS/FAIL。

- [x] **Step 1: 写失败测试**（伪造 2×2 网络 + 固定 tensors，断言 `argmax_flip`/`illegal_action_rate` 等数值）

- [x] **Step 2: 实现**

- [x] **Step 3: 运行单测通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/coslight/test_vrc_gate.py -q --tb=short
```

- [x] **Step 4: Step A 训练（smoke → 正式）**

先 smoke（2 episodes，1 worker）确认链路：

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && export PYTHONPATH=/usr/share/sumo/tools && \
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.parallel_train \
  --episodes 2 --duration 300 --workers 1 --intersections 20 --period off_peak \
  --step-length 0.1 --ai-frame-interval 1.0 --vrc-mode ideal --pressure-prior-scale 1.0 \
  --warm-start <V16 checkpoint 路径> --save algorithms/coslight/runs/vrc/step_a_smoke.pt \
  --checkpoint-dir algorithms/coslight/runs/vrc/step_a_smoke_ckpts
```

（V16 warm-start checkpoint 路径：参照 V17 训练记录；若仓库内无现成 V16，可先用 `--episodes 4` 从零训一个 format 18 骨架 smoke，再进入正式训练——正式 Step A 训练必须从 V16 warm-start 或 format 18 骨架开始，禁止从 format 17 checkpoint 直接“续训”改变既有 V17 语义。正式训练命令在 smoke 通过后、作为独立运行任务执行，本计划只给出模板，训练时长/轮次由执行者按资源门禁确认后记录到 Step A 报告。）

- [x] **Step 5: 结构门禁运行（开发集 66501–66508，ideal）**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && export PYTHONPATH=/usr/share/sumo/tools && \
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.evaluate \
  --methods model --checkpoint <step_a.pt> --seed 66500 --episodes 8 --workers 8 \
  --duration 300 --period off_peak --intersections 20 --top-k 5 \
  --step-length 0.1 --ai-frame-interval 1.0 --vrc-mode ideal \
  --vrc-probe-log algorithms/coslight/runs/vrc/step_a/probe_logs \
  --output algorithms/coslight/runs/vrc/step_a/eval.json
```

```bash
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.vrc_gate_report \
  --checkpoint <step_a.pt> --probe-log algorithms/coslight/runs/vrc/step_a/probe_logs \
  --alphas 1.0 0.5 0.3 0.1 --output algorithms/coslight/runs/vrc/step_a/gate_report.json
```

Expected: gate_report.json 输出 6 项门禁 + PASS/FAIL；**任一 FAIL → Step A FAIL，停止并版本化修订 spec**（spec §5），不得继续 Step B。

- [x] **Step 6: Commit（报告产物不入库，只提交脚本与测试）**

```bash
git add algorithms/coslight/vrc_gate_report.py algorithms/coslight/test_vrc_gate.py
git commit -m "feat(coslight): Step A structural gate report tool"
```

## Task 1.4: α 扫描与选 α（同一批 rollout）

**Files:**
- Create: `algorithms/coslight/vrc_alpha_scan.py`
- Test: `algorithms/coslight/test_vrc_alpha_scan.py`

设计（spec §4）：读取 Task 1.3 的 probe-log（同一批张量），对每个 α 用 `_model.pressure_prior_scale = α` 重算：
1. `argmax_flip(Full, NoCollab)`；2. `mean_kl`；3. `collab_logits_magnitude_ratio`；4. `top1_top2_margin`；5. `illegal_action_rate`；6. `selection_nonlocal/self/churn`；7. `prior_flip_rate(α) = argmax flip(local + α·pressure, local)`（local-only 时 pressure_prior_scale=0）。
- 选择规则：取通过结构门禁（§5）的最大 α 且 `prior_flip_rate(α) ≥ 0.05`；若 α=1.0 满足则用 1.0。
- 输出：`alpha_scan.json`（7 项 × 4 个 α + 结论 + 选中的 α + K 冻结建议）。

- [x] **Step 1: 写失败测试**（伪造 tensors：α=0 时 prior_flip_rate=0，α 大时 prior_flip_rate 增大）

- [x] **Step 2: 实现**

- [x] **Step 3: 单测通过 + 正式运行**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/coslight/test_vrc_alpha_scan.py -q --tb=short
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.vrc_alpha_scan \
  --checkpoint <step_a.pt> --probe-log algorithms/coslight/runs/vrc/step_a/probe_logs \
  --alphas 1.0 0.5 0.3 0.1 --output algorithms/coslight/runs/vrc/step_a/alpha_scan.json
```

- [x] **Step 4: Commit**

```bash
git add algorithms/coslight/vrc_alpha_scan.py algorithms/coslight/test_vrc_alpha_scan.py
git commit -m "feat(coslight): alpha scan on fixed rollout tensors"
```

**阶段 1 出口检查：** Step A 结构门禁 PASS；α 已选定（`alpha_selected`）；Step A 报告（gate_report + alpha_scan + 训练/运行记录）写入 `runs/vrc/step_a/`；`git status` 干净。

### Stage 1 执行结果（2026-08-07，代码 HEAD=`5c7a04e`）

- **训练**：Step A ideal，48 eps / 8 workers / 300 s / off_peak / 20 路口 / step 0.1 / ai_frame 1.0 / α=1.0，warm-start V16
  `runs/stage1_local_v16_curriculum600_ppo1_ep12/final.pt`；wall=656.9 s。首次 8-worker 运行因 ssh 会话 `ulimit -n=1024` 触发 `Too many open files`，以 `ulimit -n 65535` 重启后完成（**运行前提：worker 数 >1 时必须提升 nofile 软限制**）。
- **结构门禁（66501–66508，formal）**：`argmax_flip=0.3809`（[0.05,0.90] PASS）、`illegal_action_rate=0.0`（PASS）、`selection_nonlocal=1.0`（PASS）、`selection_self=0.0`（PASS）、`probe_topk_churn=0.5173`（PASS）、`mean_kl=0.003556`（[0.001,1.0] PASS）→ **step_a_pass=true**。
- **非法动作修复（结构性，非重开冻结门禁）**：`_actor_logits` 在传入 `valid_action_counts`/`action_masks` 时对非法槽 `masked_fill(-1e8)`（与 `_masked_categorical` 共用 `_legal_action_mask`，分布行为不变）；`act`/`evaluate_actions`/`_probe_policy`/`_probe_topology_policy` 与 `vrc_gate_report.recompute_logits`/`compute_seed_artifacts`（含 Full 变体）全部转发 mask。commit `f0ca48f` + `5c7a04e`。
- **α 扫描（同一批 rollout，3200 rows / 160 决策）**：`prior_flip_rate`：α=1.0→0.1488、0.5→0.1222、0.3→0.0991、0.1→0.0491；`argmax_flip`：0.381→0.439→0.486→（0.1 略增）；全部 α 结构门禁 PASS → **`alpha_selected=1.0`**（冻结规则：最大通过值，不降权）。
- **产物（`runs/vrc/step_a/`，不入库）**：`step_a.pt`（sha256 `5416f4a8…`）、`eval.json`、`probe_logs/probe_log_66501..66508.npz`、`gate_report.json`、`alpha_scan.json`、`step_a_manifest.json`、`train.log`/`eval.log`。
- **出口状态**：`git status` 干净；Stage 1 通过 → 进入 Step B。


---

# 阶段 2：Step B 真实 V2X 配置（唯一有资格进最终门禁）

## Task 2.1: Step B 配置落地 + 桥级真实语义单测

**Files:**
- Modify: `algorithms/v2x/adapters/coslight_learned.py`
- Test: `algorithms/v2x/tests/test_coslight_learned.py`

冻结配置（预注册 1.1）：渗透率 0.6；基础延迟 100 ms + 抖动 uniform ±50 ms（`latency_jitter_ms=50` → 最终 uniform[50,150]）；丢包 5%；四类消息周期 5 s；`capability_seed = network_seed = traffic_seed + 1_000_000`；TTL 10 s。

- [x] **Step 1: 写失败测试**

```python
def test_real_mode_applies_frozen_comm_config():
    bridge = LearnedV2XBridge(config=v2x_config_from_env({...pre-reg 默认...}))
    # 断言 policy_tensors 的 age/delay 与投递记录一致；丢包消息不进入候选；
    # 渗透率 0.6 → 部分车辆 v2x_enabled；无连接车辆路口 vrc_valid=False

def test_ttl_hard_filter_and_soft_age_feature():
    # 构造投递时刻：age=5.1 → 在候选且 age_norm≈0.51；age=9.9 → 在候选且 age_norm≈0.99；
    # age=10.0 → 移出候选（严格 <）；两者特征可区分

def test_cold_start_empty_candidate():
    # 首个决策时刻（无任何投递）→ candidate_mask 全 False、message_age 全 0
```

Expected: FAIL（real 模式/TTL/冷启动未实现）

- [x] **Step 2: 实现**（`policy_tensors` 增加 real 模式分支：按 `delivered_at` 计算 age、按 `sim_time` 与 `delivered_at` 计算 delay；`VRC_TTL` 从 env/构造参数读取；发布相位记录 `first_publish_times` 供 manifest）

- [x] **Step 3: 运行确认通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/v2x/tests/test_coslight_learned.py -q --tb=short
```

- [x] **Step 4: Commit**

```bash
git add algorithms/v2x/adapters/coslight_learned.py algorithms/v2x/tests/test_coslight_learned.py
git commit -m "feat(v2x): real-mode VRC bridge - TTL, freshness, penetration subset, cold start"
```


### Task 2.1 执行结果（2026-08-07，代码 HEAD=`d03effa`）

- **实现**：real 模式/TTL/冷启动语义在 Task 1.1（`02f3040` 等）已落地，本任务无需再改 `coslight_learned.py`；只补桥级真实语义单测。
- **新增单测（`test_coslight_learned.py`，7 passed）**：
  - `test_cold_start_empty_candidate`：首个决策时刻候选 mask 全 False、message_features/age/delay 全 0；
  - `test_ttl_hard_filter_and_soft_age_feature`：age 5.1→0.51、9.9→0.99 均在候选且可区分；10.0→严格 `<TTL` 移出候选、age 特征 clamp 到 1；delay=(delivered_at−sim_time)/TTL；
  - `test_real_mode_frozen_config_partial_penetration`：pen=0.6 + capability_seed=7 → car_a 网联 / car_b 非网联；仅 car_a 产生 BSM/INTENT；52 帧 SPaT 窗口内确定性丢包（51 delivered < 52 published）。
- **hub 时序语义**：`ingest_step` 内部已 `_advance(sim_time)`；测试显式 `hub.advance(sim_time)` 仅用于投递同帧消息（延迟 50–150 ms），生产路径不额外调用。
- **验证**：`pytest algorithms` 688 passed（685 + 3 新增）。
- **Commit**：`d03effa` test(v2x): real-mode VRC bridge - TTL, freshness, penetration subset, cold start

## Task 2.2: 训练路径接入 learned 桥（Step B 训练 smoke）

**Files:**
- Modify: `algorithms/coslight/parallel_train.py`
- Modify: `algorithms/coslight/controller.py`（worker 侧 `COSLIGHT_VRC_MODE` 已在 Task 1.2 就位，本任务只补训练 env 透传与校验）
- Test: `algorithms/coslight/test_parallel_train.py`（若存在；否则并入 controller 测试）

设计：`_run_sumo_worker` 已由 Task 0.5 透传 `COSLIGHT_VRC_MODE` 与 V2X env；本任务验证训练 collect 路径下 `_vrc_step`/`_vrc_policy_tensors` 被调用（用 monkeypatch 计数器），并做一次 2-episode smoke 训练。

- [x] **Step 1: 写失败测试**（monkeypatch `controller._vrc_policy_tensors` 计数，断言 collect 模式每决策调用 ≥1 次）

- [x] **Step 2: 实现**（若缺 env 透传则补齐；校验 `--vrc-mode real` 时 `--step-length 0.1` 与 `--ai-frame-interval 1.0` 必须显式传——不一致直接 parser.error，防静默动力学漂移）

```python
if args.vrc_mode != "off":
    if not math.isclose(args.step_length, 0.1, rel_tol=0.0, abs_tol=1e-9):
        parser.error("vrc training requires --step-length 0.1 (pre-reg §1)")
    if not math.isclose(args.ai_frame_interval, 1.0, rel_tol=0.0, abs_tol=1e-9):
        parser.error("vrc training requires --ai-frame-interval 1.0 (pre-reg §1)")
```

- [x] **Step 3: 单测 + smoke**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/coslight/test_parallel_train.py -q --tb=short 2>/dev/null || true
# smoke（2 episodes，1 worker，real 模式）：
export PYTHONPATH=/usr/share/sumo/tools && \
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.parallel_train \
  --episodes 2 --duration 300 --workers 1 --intersections 20 --period off_peak \
  --step-length 0.1 --ai-frame-interval 1.0 --vrc-mode real \
  --v2x-penetration 0.6 --v2x-capability-seed 67501 --v2x-network-seed 67501 \
  --v2x-default-latency-ms 100 --v2x-latency-jitter-ms 50 --v2x-drop-rate 0.05 \
  --pressure-prior-scale <alpha_selected> \
  --save algorithms/coslight/runs/vrc/step_b_smoke.pt --checkpoint-dir algorithms/coslight/runs/vrc/step_b_smoke_ckpts
```

（seed 示例：dev seed 66501 → communication seed `1_066_501 = traffic_seed + 1_000_000`（预注册 1.1）；正式训练/eval 用 `--v2x-paired-seeds` 按每 episode 自动派生，禁止用单一 comm seed 跑全部 episode。）

- [x] **Step 4: Commit**

```bash
git add algorithms/coslight/parallel_train.py algorithms/coslight/controller.py
git commit -m "feat(coslight): enforce vrc real-mode run config + training smoke"
```


### Task 2.2 执行结果（2026-08-07，代码 HEAD=`0bb76eb`）

- **实现**：VRC env 透传与 collect 路径张量已在 `8d08e05` 落地；本任务补齐 `--vrc-mode != off` 时 `--step-length 0.1` / `--ai-frame-interval 1.0` 的 `parser.error` 硬校验（防静默动力学漂移）；并新增 `--v2x-paired-seeds`：按预注册 1.1 每 episode 派生 `capability_seed = network_seed = traffic_seed + 1_000_000`（修复计划模板“单一 comm seed”与冻结定义不一致的问题）。
- **单测**：`test_parallel_train.py` 新增 3 个 parser 校验测试 + 1 个 paired-seeds 派生测试；`pytest algorithms` 714 passed。
- **real smoke（2 eps / 1 worker）**：exit 0，wall=179 s；checkpoint `algorithms/coslight/runs/vrc/step_b_smoke.pt`；无 `torch.autograd.grad` 崩溃；`switch_applied` 100%。
- **Commit**：`0bb76eb` feat(coslight): enforce vrc real-mode run config + training smoke（含 paired-seeds）。

## Task 2.3: Step B 正式训练（独立运行任务）

- [x] **Step 1: 运行命令模板**（已执行，见下方运行记录）（在 smoke 通过、资源门禁确认后执行；训练轮次/时长以完成记录为准，写入 `runs/vrc/step_b/training_manifest.json`）

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && export PYTHONPATH=/usr/share/sumo/tools && \
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.parallel_train \
  --episodes 200 --duration 300 --workers 8 --intersections 20 --period off_peak \
  --step-length 0.1 --ai-frame-interval 1.0 --vrc-mode real \
  --v2x-penetration 0.6 --v2x-paired-seeds \
  --v2x-default-latency-ms 100 --v2x-latency-jitter-ms 50 --v2x-drop-rate 0.05 --v2x-interval-s 5 \
  --vrc-ttl-s 10.0 --pressure-prior-scale <alpha_selected> --top-k 5 \
  --warm-start <V16 checkpoint 路径> \
  --save algorithms/coslight/runs/vrc/step_b/final.pt --checkpoint-dir algorithms/coslight/runs/vrc/step_b/checkpoints
```

- [x] **Step 2: 训练完成记录**（已写入，见下方执行结果）（episode 数、耗时、checkpoint hash、training_config 摘要、α/K 值）写入 `runs/vrc/step_b/training_manifest.json`


### Task 2.3 运行记录（进行中，2026-08-07 01:13 CST 启动）

- 命令：200 eps / 8 workers / 300 s / off_peak / 20 路口 / step 0.1 / ai_frame 1.0 / `--vrc-mode real` / pen 0.6 / `--v2x-paired-seeds`（每 episode comm seed = traffic_seed + 1_000_000）/ 延迟 100±50 ms / 丢包 5% / 周期 5 s / TTL 10 s / α=1.0 / K=5 / warm-start V16（`runs/stage1_local_v16_curriculum600_ppo1_ep12/final.pt`）；`ulimit -n 65535`，setsid nohup 后台。
- PID 1758052；日志 `algorithms/coslight/runs/vrc/step_b/train.log`；checkpoint 目录 `algorithms/coslight/runs/vrc/step_b/checkpoints`。
- Step 2（training_manifest.json：episode 数/耗时/checkpoint hash/α/K/training_config 摘要）在训练结束后填写。


### Task 2.3 执行结果（完成，2026-08-07 01:59 CST）

- **训练完成**：200 eps / 25/25 batch OK；wall=2745.6 s（≈45.8 min）；`final.pt` 已保存；`training_manifest.json` 已写入 `runs/vrc/step_b/`（episodes=200、wall_time_s=2746.0、checkpoint sha256=`bfd3c99a4cffc36d1cb2ac695620d16aa4f44df32a325eebbdec0b1765267817`、α=1.0、K=5、step 0.1、ai_frame 1.0、representative comm seed=1_066_501）。
- **V2X config（预注册 1.1 冻结值）**：pen 0.6 / 延迟 100±50 ms / 丢包 5% / 周期 5 s / TTL 10 s / 配对 comm seed（每 episode `traffic_seed + 1_000_000`）。

## Task 2.4: Step B 结构门禁 + 时序/候选审计（开发集 66501–66508，real）

- [x] **Step 1: 运行评估与门禁报告**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && export PYTHONPATH=/usr/share/sumo/tools && \
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.evaluate \
  --methods model --checkpoint <step_b.pt> --seed 66500 --episodes 8 --workers 8 \
  --duration 300 --period off_peak --intersections 20 --top-k 5 \
  --step-length 0.1 --ai-frame-interval 1.0 --vrc-mode real \
  --v2x-penetration 0.6 --v2x-paired-seeds \
  --v2x-default-latency-ms 100 --v2x-latency-jitter-ms 50 --v2x-drop-rate 0.05 \
  --vrc-ttl-s 10.0 --vrc-probe-log algorithms/coslight/runs/vrc/step_b/probe_logs \
  --output algorithms/coslight/runs/vrc/step_b/eval.json
```

```bash
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.vrc_gate_report \
  --checkpoint <step_b.pt> --probe-log algorithms/coslight/runs/vrc/step_b/probe_logs \
  --alphas <alpha_selected> --output algorithms/coslight/runs/vrc/step_b/gate_report.json
```

Expected: 结构门禁 6 项 PASS（spec §5，real 配置下）。**任一 FAIL → 版本化修订，不得进入最终评估。**

- [x] **Step 2: 时序/候选审计脚本**（并入 vrc_gate_report 或独立小脚本）：输出每个 seed 的
  - 决策时刻列表（`simulation_time`）、每决策的 `|C_i(t)|` 分布（期望：首个决策 0，其余 ≈ 19 × (1−drop)）；
  - 首条 SPaT 发布/投递时刻（冷启动持续时间）；
  - age/delay 统计（`age_norm` 均值、分位数）；
  - 断言：`|C_i(t)| > 0` 的决策占比 > 0.5（否则结构门禁失效，视为 FAIL）；
  - 发布相位（首条消息时刻）与 `capability_seed/network_seed` 派生写入 `runs/vrc/step_b/timing_audit.json`（预注册 4.6 manifest 记录项）。

- [x] **Step 3: Commit（脚本）**

```bash
git add algorithms/coslight/vrc_gate_report.py  # 若审计并入
git commit -m "feat(coslight): step B timing/candidate audit"
```


### Task 2.4 Step 2/3 执行结果（2026-08-07，代码 HEAD=`4fed63f`）

- **脚本**：`algorithms/coslight/vrc_timing_audit.py`（纯 numpy，不依赖 torch/SUMO）+ 9 个单测（冷启动、|C_i(t)| 分布、nonempty>0.5 判定、age/delay 分位数、`delivered_at = t − age×TTL` / `publish_at = delivered_at − delay×TTL`、TTL 缩放、坏 npz）。
- **推导口径（重要）**：probe log 仅保留每源最新 SPaT 且 age/delay 已 clamp [0,1]，因此 `first_delivered_at/first_publish_at` 仅在首见证据 fresh（age_norm<1 且 delay_norm<1）时精确；否则输出 upper-bound + 始终安全的 `first_seen_at` + `cold_start_inferred: exact|upper_bound|none`（脚本与输出均已实现）。
- **smoke**：ideal probe（step_a，8 seeds）全 pass，nonempty 行占比 0.95（>0.5）。
- **Commit**：`4fed63f` feat(coslight): step B timing/candidate audit。
- **Step 1（real 门禁 + 正式审计）**：待 Task 2.3 训练完成后执行（evaluate → vrc_gate_report → vrc_timing_audit）。


### Task 2.4 Step 1 执行结果（2026-08-07，代码 HEAD=`86ff35c`）

- **评估**：`evaluate --vrc-mode real --v2x-paired-seeds`，8 个开发 seed（66501–66508）全部 complete；每 seed `capability_seed = network_seed = traffic_seed + 1_000_000`（如 66501→1_066_501），probe logs 写入 `runs/vrc/step_b/probe_logs/`。
- **结构门禁 6 项全 PASS**（real 配置，α=1.0）：argmax_flip=0.405（[0.05,0.90]）、illegal_action_rate=0、selection_nonlocal=1.0（>0.05）、selection_self=0.0（<0.95）、probe_topk_churn=0.569（>0）、mean_kl=0.107（[0.001,1.0]）。报告：`runs/vrc/step_b/gate_report.json`。
- **时序/候选审计**：`runs/vrc/step_b/timing_audit.json`，8 seeds 全 pass；每 seed 决策时刻 20 个（5s–290s），`|C_i(t)|` mean≈16.5（max 19），首条 SPaT 发布/投递时刻与 cold-start 均记录；nonempty 判定 > 0.5。
- **evaluate 配对种子前置**：`--v2x-paired-seeds` 已在 `86ff35c` 落地（含 2 个端到端单测）；`pytest algorithms` 716 passed。

## Task 2.5: α/K 冻结记录与 Step B 出口

- [x] **Step 1: 冻结记录**：将 `alpha_selected`、`K=5`、Step B checkpoint hash、`V2X config hash`、`probe/gate/audit` 报告路径写入 `runs/vrc/step_b/step_b_freeze.json`（预注册 manifest 的 `technical-route` 输入）。
- [x] **Step 2: 出口检查**：`git status` 干净；Step B 结构门禁 PASS；冻结记录完整；**不运行 77501–77510**。

### Task 2.5 执行结果（2026-08-07）

- `runs/vrc/step_b/step_b_freeze.json` 已写入：α=1.0、K=5、checkpoint sha256=`bfd3c99a…`、V2X config hash=`sha256:b22468dadc32547c324b557ce…`（representative seed 1_066_501，逐 seed hash 见 manifest note）、gate/timing/eval/manifest/integration_audit 路径齐全；`gates_pass=true`。
- **出口检查**：`git status` 干净（runs/ 为 gitignore）；Step B 结构门禁 PASS；**未运行 77501–77510**。

---

# 阶段 3：NoCollab 最终评估模式收口与交接



## Task 3.1: NoCollab 最终评估模式（evaluate 入口收口）

**Files:**
- Modify: `algorithms/coslight/evaluate.py`
- Test: `algorithms/v2x/tests/test_coslight_learned.py`（nocollab 桥已测）+ `algorithms/coslight/test_controller.py`

设计（预注册 1.2/方案 3 §2.5）：
- `--vrc-mode nocollab`：同 checkpoint；桥不启动 hub（不消耗通信种子）；`candidate_mask` 全 False → `z^collab=0`；本地分支与 Full 逐元素相同（由 Task 0.4a 数值等价单测保证）。
- 评估输出与 Full 完全同 schema；`_run_evaluation` 的 result 中增加 `"vrc_mode"` 字段（manifest 记录）。

- [x] **Step 1: 写失败测试**（`_run_evaluation` 或桥级：nocollab 模式 `policy_tensors` 全 False 且 hub 为 None；evaluate CLI `--vrc-mode nocollab` 不报错且设置正确 env）

- [x] **Step 2: 实现**（evaluate 校验：`--vrc-mode nocollab` 需要 `--checkpoint`；`nocollab` 与 `--v2x-collab` 互斥）

- [x] **Step 3: 单测通过**

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && /home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms/v2x/tests/test_coslight_learned.py algorithms/coslight/test_controller.py -q --tb=short
```

- [x] **Step 4: Commit**

```bash
git add algorithms/coslight/evaluate.py
git commit -m "feat(coslight): NoCollab eval mode (empty candidate, no hub, same checkpoint)"
```


### Task 3.1 执行结果（2026-08-07，代码 HEAD=`5dc6466`）

- **实现**：evaluate `--vrc-mode nocollab` 强制传 `--checkpoint`（文件须存在）；与 `--v2x-collab` 互斥（parser.error）；`_run_evaluation` result 增加 `vrc_mode` 字段（complete/failed 均含）。
- **单测**：`test_evaluate.py` 新增 4 个（校验、互斥、worker env + result 字段、CLI 端到端）+ `preserved_rng` fixture（修复 `_run_evaluation` 进程内调用改变全局 torch 线程数/RNG 导致的顺序相关失败）。
- **验证**：`pytest algorithms` 714 passed。
- **Commit**：`5dc6466` feat(coslight): NoCollab eval mode (empty candidate, no hub, same checkpoint)。

## Task 3.2: M0 对齐集成审计（不跑最终集）

- [x] **Step 1: 生成集成审计 JSON**（`algorithms/coslight/vrc_integration_audit.py` 或并入既有工具）：校验并记录
  1. `ai_frame_interval_seconds` 实际生效值 == 1.0（evaluate/train config）；
  2. `step_length` 实际生效值 == 0.1（VRC 命令）；
  3. 发布相位/首条消息时刻（来自 timing_audit）；
  4. capability hash 字符串（`f"{capability_seed}|capability|{vehicle_id}"`）；
  5. `V2X config hash`（`V2XConfig.to_dict()` 的 sha256，含 penetration/latency/drop/seed/interval）；
  6. `delivered_at`/TTL 行为（Task 2.1 单测 + timing_audit）；
  7. `pressure_prior_scale`/K/checkpoint hash（Step B 冻结记录）；
  8. 结构门禁 6 项结果与 Step A/B 报告路径。
  输出 `runs/vrc/step_b/integration_audit.json`（预注册 manifest 的前置素材）。
- [x] **Step 2: Commit（脚本）**

```bash
git add algorithms/coslight/vrc_integration_audit.py
git commit -m "feat(coslight): vrc integration audit for preregistration manifest"
```


### Task 3.2 执行结果（2026-08-07，代码 HEAD=`c28669a`）

- **脚本**：`algorithms/coslight/vrc_integration_audit.py` + 9 个单测；8 项审计全字段（ai_frame/step_length/发布相位/capability hash/V2X config hash/TTL/freeze/门禁结果），缺失输入优雅降级 `pending`（RC=0）。
- **口径**：V2X config hash = `sha256(json.dumps(V2XConfig.to_dict(), sort_keys=True, separators=(",", ":")))`（to_dict 全量 15 键）；capability hash 与 `entities.resolve_v2x_enabled`（`f"{capability_seed}|capability|{vehicle_id}"`）交叉验证。
- **验证**：单测 9 passed；CLI 默认路径全缺失 → 8 项 pending、RC=0。
- **Commit**：`c28669a` feat(coslight): vrc integration audit for preregistration manifest。


### Task 3.2 Step 1 执行结果（2026-08-07）

- `runs/vrc/step_b/integration_audit.json`：8/8 项 **pass**（ai_frame/step_length/first_publish/capability_hash/v2x_config_hash/delivered_at_ttl/freeze_record/structural_gates），overall=pass；输入源含 Step A/B gate 报告、timing_audit、training_manifest、step_b_freeze。

## Task 3.3: 交接与最终评估前置条件清单

- [x] **Step 1: 写交接说明**（`docs/superpowers/plans/2026-08-06-coslight-vrc-scheme3.md` 末尾追加“执行结果”小节由执行者填写；并在仓库记录一份 `runs/vrc/step_b/HANDOFF.md`）：
  - 冻结工件：Step B checkpoint（hash）、α、K、V2X config hash、结构门禁报告、integration_audit.json；
  - 前置条件（最终评估开始前必须满足）：`algorithms/evaluation/preregistration_vrc.py` 就绪（M0 工作流）、metrics.py all-departed 提交、exposure 补齐、最终评估只跑一次 77501–77510、worktree `repository_dirty=false`；
  - 明确列出“本计划未完成/未承诺”项：最终主/非劣/安全门禁判定、锚点选择、manifest 正式生成。
- [x] **Step 2: Commit**

```bash
git add docs/superpowers/plans/2026-08-06-coslight-vrc-scheme3.md runs/vrc/step_b/HANDOFF.md
git commit -m "docs(vrc): scheme3 handoff checklist"
```

---

## 交接方式（计划执行阶段）

1. **Subagent-Driven（推荐）**：用 superpowers:subagent-driven-development，按阶段切分（Phase 0 各 Task 写集不相交；Phase 1/2 的 SUMO/训练运行任务由主线程串行把关，子代理只做实现与单测）。
2. **Inline Execution**：superpowers:executing-plans 顺序执行，每个 Task 的“运行确认”必须实跑并通过后再进入下一个。

**执行纪律（所有执行者）**：每个 Task 结束必须 `git status` 干净 + 目标测试通过 + 对应 commit；禁止把“实验运行”与“实现”混在同一任务；发现 spec/代码冲突按第 8 条约束处理。


### Task 3.3 执行结果（2026-08-07）

- `runs/vrc/step_b/HANDOFF.md` 已写入（冻结工件、最终评估前置条件、未承诺项）。
- **Commit**：docs(vrc): scheme3 handoff checklist + step B execution results（本提交）。

