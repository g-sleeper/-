# CoSLight VRC 方案 3 技术路线设计（Scheme 3 Technical Design）

- 日期：2026-08-06
- 状态：**设计冻结（v1.2）**（v1.1 按评审收紧：候选集三条件公式、消息新鲜度软特征、α 选择稳定性条款、TTL 时间粒度/发布相位/冷启动；v1.2 为版本化修订：actor 编码措辞对齐实际实现 `use_local_actor_encoder=True`，并冻结训练/评估执行配置对齐，见 §6.4/§10）
- 前置依赖：`docs/superpowers/specs/2026-08-06-vrc-preregistration-design.md`（v1.1，冻结）
- 分支：`feature/rl`
- 范围：只定义 VRC 技术结构与验证规程；性能成功标准全部由预注册 spec 定义，本文不重复、不修改

## 0. 目标与主 claim

主 claim（冻结）：

> 经过真实通信约束投递的 V2X 信息，通过学习型 Top-K 协作机制**直接改变信号动作**（动作/相位相关的协作 logits），且相比同 checkpoint、协作输入置零的 NoCollab 产生统计显著的因果改善。

- V2X rule engine（`algorithms/v2x/collab/` 规则族）本轮**只做 SHADOW**：不参与主动作、不参与主 H1、不参与消融。若未来 ACTIVE 并入主控制，需单独版本化技术协议与新消融定义，不得并入本轮。
- 性能门禁、锚点、统计规程、安全门禁、最终集规则：全部沿用预注册 v1.1，本文只冻结“怎么建模型、怎么证明协作因果”。

## 1. 主控制结构（冻结）

对每个受控路口 `i`、动作 `a`：

```
z_{i,a} = z^local_{i,a} + α · z^pressure_{i,a} + z^collab_{i,a}
```

- `z^local`：本地策略 logits。**严格只依赖 `i` 自身观测**：actor 编码路径在冻结配置 `use_local_actor_encoder=True` 下完全逐 agent 编码（`encode()` 直接返回 `obs_embed` 的逐 agent 嵌入，不经过 transformer，不存在跨 agent 混合；Full 与 NoCollab 相同，见 2.4），协作消息不进入 `z^local` 的计算图。该约束保证预注册 1.2 的冻结公式在 tensor 级成立（Full 与 NoCollab 的 `z^policy` 逐元素相同）。
- `z^pressure`：pressure prior。沿用现有实现 `pressure_prior_scale · (pressure_feature + (w−1)) + hold_prior_bias · current_phase_feature`（`controller.py` `_actor_logits`）。`α = pressure_prior_scale`，扫描规程见 §4。
- `z^collab`：协作 logits。`z^collab_{i,a} = collab_bias( collab_ctx_i )[a]`，其中 `collab_ctx_i = mean_{j ∈ TopK_i(C_i(t))} m_j`，`m_j` = 经 V2X Hub 实际投递的交叉口 `j` 的状态消息编码（见 2.3）。`collab_bias` 为动作/相位相关的 per-action 偏置（已实现，`controller.py:639-645`，末层 zero-init）。
- **候选为空**（`C_i(t) = ∅`）：`collab_ctx_i = 0`、`z^collab_{i,a} = 0`（精确零，不含残差噪声）。
- **自身排除**：`i ∉ C_i(t)`（自身状态只走 `z^local`/`z^pressure` 分支，不计入协作者 Top-K）。

## 2. 候选集、消息与防旁路（冻结定义）

### 2.1 实际候选集

```
C_i(t) = { j ≠ i | m_{j→i}^{delivered} = 1 ∧ age_j < TTL ∧ quality_j > 0 }
```

- **候选全集**：20 个受控路口（`xiongan_20`），但**候选集合不是“全部路口减自身”**：`C_i(t)` 必须是通信层过滤后的可用集合，三条件缺一即排除。
  1. `m_{j→i}^{delivered} = 1`：消息经 `V2XHub` 的 `publish → pending 队列 → deliver` 路径实际投递（`hub.py:272-338`），受冻结通信配置约束（预注册 1.1：渗透率 0.6、延迟 uniform[50,150] ms、丢包 5%、周期 5 s）；
  2. `age_j < TTL`：未过期（见下）；
  3. `quality_j > 0`：消息质量有效——payload 满足消息类型必填字段（复用 `validate_draft` 语义，消费侧复检）；车辆派生特征可用；**无连接车辆导致车辆派生特征缺失 → `quality_j = 0` → 排除**。
- **禁止全局邻居 attention（硬约束）**：Top-K 的输入只能是 `C_i(t)` 的消息特征集；**禁止**把全部 19 个路口状态（或完整邻接 topology）直接喂入 attention 后再选 Top-K。即使某时刻 `|C_i(t)| = 19`（ideal delivery 或全投递），输入路径也必须是“发布 → Hub → 投递 → delivered set → Top-K”，不允许旁路读全局 joint state。
- **新鲜度/TTL（hard filter + soft feature，见 2.3）**：消息携带 `delivered_at`（Hub 投递时刻，当前只写进 logger，需落进消息对象），消费时 `age = now − delivered_at`；`age ≥ TTL` → 移出候选集，**且不允许只做删除而不把新鲜度输入模型**。**TTL 冻结值 = 10.0 s**，Step B 生效。
- **TTL 与项目时间粒度（冻结）**：`sim_time` 秒制、SUMO step 0.1 s 量化投递时刻。TTL = 10.0 s = 100 个仿真步 = 10 个观测间隔（`ai_frame_interval_seconds=1.0`）= 2 × 消息周期 5 s。`age` 在观测/决策时刻采样（1.0 s 粒度），`age_norm = clamp(age / TTL, 0, 1)`；step 0.1 对 `age` 的分辨率影响可忽略（归一化后 < 0.01）。
- **发布相位与冷启动（冻结）**：消息生成循环的起始相位（首条消息 sim_time）与各源偏移在 M0/实现时冻结并写入 manifest（预注册 1.1 已要求记录首条消息时刻）；仿真初期首个投递到达前 `C_i(t)=∅` → `z^collab=0`（与 NoCollab 该时刻行为一致），禁止用零向量伪装消息。
- **渗透率语义（冻结）**：渗透率 0.6 作用于**消息内容**——交叉口 `j` 的车辆派生特征（车道计数/排队/占用/速度/等待）只统计已连接车辆（由 `capability_seed` 采样的 60% 子集），与 RSM/BSM 感知口径一致；**若 `j` 周边连接车辆不足导致车辆派生特征缺失，该消息 `valid=false`，移出候选集**。即：延迟/丢包/TTL 改变候选集合；渗透率同时改变消息内容与“无连接车辆时”的候选可用性。两者都必须真实进入计算图，禁止只做表面接线。
  - 注：这是对“渗透率改变候选集合”的可执行界定；交叉口级消息本身（SPaT 类基础设施消息）不被车辆渗透率过滤，渗透率通过内容与有效性子集体现。

### 2.2 Top-K 选择（冻结）

- 协作消息编码后得到消息特征集 `{m_j | j ∈ C_i(t)}`；Top-K 选择分数沿用 V17 的点积形式，但**输入改为“自身表示 × 消息特征”**：`target_projection(local_i) · source_projection(m_j) / √hidden`（`controller.py:706-720` 的 target/source 投影复用，输入从“全 agent encoded”改为自身表示与消息特征），**候选仅限 `C_i(t)`**，自身与未投递路口不得出现在候选分布中。
- `K = 5` 为开发默认（与现状 `--top-k 5` 一致）；最终 `K` 在开发阶段结束前冻结并写入 manifest，禁止最终评估阶段调整。
- **候选不足 K**：`k_eff = min(K, |C_i(t)|)`，只聚合现有消息，**不用虚假零候选补齐**；聚合仍取均值。批处理中变长 `k_eff` 的实现必须支持，并有单测（见 §7）。
- 选择多样性沿用 V17 runbook 指标：`selection_nonlocal`、`selection_self`、`probe_topk_churn`（值冻结见 §5）。

### 2.3 消息编码与新鲜度编码（冻结）

- 协作消息 `m_{j→i}` 的 payload = 交叉口 `j` 的本地状态（相位 + 车道特征 + 车辆派生特征），由 `j` 自身发布（见 §6.2 接线）。
- **冻结消息输入元组**（每条候选消息，`j ∈ C_i(t)`）：

```
m_j(t) = [ encoded_state_j , age_norm_j , delivery_delay_norm_j ]
```

外加批处理级 `validity_mask`（区分真实消息与 padding，见下）：

- `encoded_state_j`：`msg_encoder(payload_j)`，`msg_encoder` 为新增独立层（reinit，可从 `context_projection` 拷贝初始化）；
- `age_norm_j = clamp(age_j / TTL, 0, 1)`：**soft freshness feature**，模型可见并可学习加权——9.9 s 与 5.1 s 的消息在特征上必须可区分，不允许把“过期删除”当作唯一新鲜度机制；
- `delivery_delay_norm_j = clamp((delivered_at_j − generated_at_j) / TTL, 0, 1)`：投递延迟（Step A 恒 0）；
- `validity_mask`：批处理中候选不足 K 时用于区分真实消息与 padding（padding 位置不参与聚合）；NoCollab 全 0。
- **TTL 是 hard filter**（`age ≥ TTL` → 整体移出候选集、不进计算图）；**age/delay 是 soft weighting**（进入消息向量）。两者都必须实现，缺一不可。
- **Step A（ideal delivery）**：`age_norm ≡ 0`、`delivery_delay_norm ≡ 0`，但编码器、候选 mask、时间戳接口与 Step B 完全相同——只把传输层设为 ideal（100% 投递、零延迟、渗透率 1.0、无 TTL 失效）。
- **Step B**：冻结通信配置（预注册 1.1）+ TTL 10 s + 动态 delivered 集 + `age_norm`/`delivery_delay_norm` 真实生效。

### 2.4 禁止信息旁路（冻结，结构上保证）

1. **本地分支严格自身（v1.2 措辞对齐实现）**：actor 编码路径（`encode()` → `actor_head`/`phase_actor_head`/`phase_scorer`）在冻结配置 `use_local_actor_encoder=True` 下**完全绕过 transformer**——`encode()` 直接返回 `obs_embed(observations)`（`controller.py:685-687`），即逐 agent 的 per-agent 非线性变换，结构上不存在跨 agent 混合。**结构门控必须校验该开关恒为 True**（禁止切换为全局 transformer 编码路径）；transformer 权重仅保留用于历史/兼容路径，不参与 VRC actor 编码。delivered 协作者信息不进入 `z^local` 的计算图。
2. **协作分支只消费 Hub 消息**：`z^collab` 的输入只能是 `C_i(t)` 中消息经 `msg_encoder` 的编码；actor 分支只消费 `i` 自身 obs 与已投递消息（critic 分支仍可用全局观测，但不参与动作决策），从结构上排除旁路。
3. **Top-K 候选掩码** = `C_i(t)`（不含自身）；未投递/过期/非法消息不出现在候选分布中。

- 禁止从 SUMO、全局 controller、后端直接读取邻居真实 lane state / joint state / 未投递消息。
- **可验证性**：单测要求“`C_i(t) = ∅` 时输出与 NoCollab 完全一致”（数值相等，见 §7）；“对任意 `j ∉ C_i(t)`，扰动 `obs_j` 不改变 `i` 的 logits 与梯度”。
- 集中式 critic（`values()`）不参与动作决策，保持全局可见，不受本约束（CTDE 常规做法；最终评估只用 actor 的 deterministic argmax）。

### 2.5 NoCollab（tensor 级介入点，冻结）

介入点 = **在 learned Top-K 聚合之前将 delivered 候选集置空**：

```
delivered V2X messages → [NoCollab: C_i(t) := ∅] → Top-K 聚合 → collab_ctx_i = 0 → z^collab = 0
```

- 同 checkpoint、同权重、同本地观测、同 pressure prior 形式与 `α`、同动作 mask、同 deterministic argmax、同交通 seed。
- 不运行通信网络、不消耗通信种子；`C_i(t) := ∅`，`collab_ctx_i = 0`，`z^collab = 0`；本地分支与 Full 逐元素相同（自身掩码一致）。
- 单测：NoCollab 输出 == 同一 checkpoint 下“仅自身输入 + 协作候选空”的输出（数值相等）。

## 3. 两阶段验证（Step A → Step B）

### 3.1 Step A：ideal-delivery 结构验证（不进最终 VRC 门禁）

- 传输层 ideal：渗透率 1.0、零延迟、零丢包、无 TTL 失效；此时 `C_i(t)` 恰好等于全部 19 个其他路口——**但这是 ideal 投递的结果，不是绕过通信层**：路径仍是“发布 → Hub → 投递 → delivered set → Top-K”，与 Step B 共用同一接口与候选构建代码。
- 接口与 Step B 完全一致：同一消息编码器、候选 mask 张量、时间戳、Top-K 逻辑、freshness 字段（`age_norm ≡ 0`、`delivery_delay_norm ≡ 0`）。
- 目的：验证“将来真正要用的结构”能否让协作显著改变动作（诊断），不承诺性能。
- 产出：Step A 结构门禁报告（§5）+ 训练好的 Step A 模型（仅作 Step B 初始化来源或结构诊断）。

### 3.2 Step B：真实 V2X-in-the-loop（唯一有资格进最终门禁）

- 接入冻结通信配置：渗透率 0.6、延迟 uniform[50,150] ms、丢包 5%、消息周期 5 s、TTL 10 s、配对通信种子（`traffic_seed + 1_000_000`，域分离见预注册 1.1）。
- 动态 delivered 集、TTL/过期判定、缺失/陈旧显式编码全部生效。
- **只有 Step B 模型有资格参加预注册最终 VRC 门禁**（H1、非劣、安全、NoCollab 全部针对 Step B checkpoint 判定）。
- Step A 模型不得作为最终主方法；只能作为 warm-start 来源或诊断。

## 4. pressure prior scale（α）扫描规程（冻结）

- **不预先冻死 `α = 0.3`**。现有证据只说明 `α=1.0` 压制协作（V17 gate report 20260804：协作者 context 清零 → argmax 翻转率 0.000；pressure prior 关闭 → 0.138-0.150；prior 占 logits 约 95%），不证明 0.3 最优。
- 扫描集合：`α ∈ {1.0, 0.5, 0.3, 0.1}`，在开发集 `66501-66508` 上、**同一批 rollout**（固定 observation 与协作输出）比较，避免 rollout 噪声污染。
- 每个 α 测量（冻结指标名）：
  1. `argmax_flip(Full, NoCollab)`——同一 rollout 上逐决策时刻动作翻转率；
  2. `mean_kl(π_Full ‖ π_NoCollab)`；
  3. `collab_logits_magnitude_ratio = mean|z^collab| / mean|z^pressure|`（诊断，不判门禁）；
  4. `top1_top2_margin`（诊断）；
  5. `illegal_action_rate`（动作 mask 回归，必须 = 0）；
  6. 选择多样性：`selection_nonlocal`、`selection_self`、`probe_topk_churn`；
  7. `prior_flip_rate(α) = argmax flip( local + α·pressure , local )`——度量 pressure prior 在该 α 下对动作的实际影响（“不破坏本地基线稳定性”的操作化：降权后 prior 仍须保留可观测的归纳偏置）。
- **选择规则（冻结）**：取通过结构门禁（§5）的**最大 α**，且满足 `prior_flip_rate(α) ≥ 0.05`（prior 不能因降权而事实性消失）；`argmax_flip ≥ 0.05` 为协作沿用底线。若 `α=1.0` 同时满足，就用 1.0，不为了放大协作而人为降权。**不冻结任何具体 α 值（尤其不预置 0.3）**；只有“搜索空间 {1.0,0.5,0.3,0.1} + 最大通过值”是冻结的。
- 实现：`pressure_prior_scale` 已能从 checkpoint `training_config` 加载（`controller.py:4712-4713`）；`parallel_train.py:545-546` 的“必须等于 PRESSURE_PRIOR_SCALE”校验改为参数化（仅限 algorithms/ 内）。
- 若全部 α 均不通过结构门禁 → Step A 门禁 FAIL，必须版本化重开（调整消息编码/聚合/结构，不得静默改门禁阈值）。

## 5. 结构门禁（Step A，冻结；开发集专用）

| # | 指标 | 门禁 |
|---|---|---|
| 1 | `argmax_flip(Full, NoCollab)` | ∈ [0.05, 0.90] |
| 2 | `illegal_action_rate` | = 0 |
| 3 | `selection_nonlocal` | > 0.05 |
| 4 | `selection_self` | < 0.95 |
| 5 | `probe_topk_churn` | > 0 |
| 6 | `mean_kl(π_Full ‖ π_NoCollab)` | ∈ [0.001, 1.0]（sanity） |

- 全部在开发集 `66501-66508`、同一 rollout、deterministic argmax、`ai_frame_interval_seconds=1.0`、step 0.1 下计算。
- `prior_flip_rate(α)` 与 α 选择（§4 规则 7）在 §5 结构门禁**通过之后**执行：先证明协作能改变动作（门禁 1-6），再选满足稳定性条款的最大 α。
- 任一 FAIL → Step A FAIL → 重新设计并版本化修订本 spec，不得继续 Step B 或进入最终门禁。
- 通过 → 进入 Step B；α 按 §4 规则确定。

## 6. 实现范围与接线（只动 algorithms/）

### 6.1 新增文件

- `algorithms/v2x/adapters/coslight_learned.py`：learned VRC 桥（与 SHADOW 规则桥 `coslight.py` 独立）。
  - 每交叉口 `j` 发布本地状态消息（复用 SPaT 消息类型、payload 扩展本地特征 + 车辆派生特征；仅扩展 `algorithms/v2x/protocol.py` 的 payload schema，不触碰 backend/SUMO）；
  - 暴露 `delivered_set(now) -> {j: (message, delivered_at)}`；
  - 构建 `candidate_mask` 张量 `[batch, agents, agents]`（`True = j ∈ C_i(t)`，对角线恒 False）与 `age_norm` 张量；
  - 提供 NoCollab 模式（`candidate_mask` 全 False、不消耗通信种子）。

### 6.2 修改文件（algorithms/ 内）

- `algorithms/coslight/controller.py`：
  - `act()` / `_actor_logits()` 新增 `candidate_mask` 与 `message_age` 参数（缺省 None = 全候选，兼容旧 checkpoint/测试）；
  - actor 编码路径恒为 `use_local_actor_encoder=True`（`encode()` 直接返回逐 agent 的 `obs_embed`，不经 transformer；Full/NoCollab 一致，禁止切换全局编码）；`select_collaborators()` 的 `available` 掩码改为 `C_i(t)`（现为全 True）；
  - 新增 `msg_encoder`（reinit，可从 `context_projection` 拷贝初始化）；`selected_collaborator_context()` 改为聚合消息特征并支持 `k_eff = min(K, |C_i(t)|)` 变长聚合（`validity_mask` 区分真实消息与 padding）；
  - 消息向量 = `[encoded_state, age_norm, delivery_delay_norm]`（2.3），Top-K 输入严格来自 `C_i(t)`。
- `algorithms/coslight/parallel_train.py`：训练路径接入 `coslight_learned` 桥（当前完全未接 hub）；`pressure_prior_scale` 参数化；α 扫描 CLI/env 入口。
- `algorithms/coslight/evaluate.py`：新增 `V2XConfig` CLI/env 入口（预注册 4.6 前置），使 1.1 参数可复现。
- `algorithms/v2x/messages.py` / `algorithms/v2x/hub.py`：`V2XMessage` 增加 `delivered_at`（投递时刻，Hub 在 deliver 时写入）；保留 `sim_time`（生成时刻）作 `generated_at`；消费侧计算 `age`。
- `algorithms/v2x/entities.py`：capability 域标签 `f"{capability_seed}|capability|{vehicle_id}"`（预注册 4.6 前置）。
- 测试：`test_controller.py` 扩展（mask 单测、NoCollab 数值等价、变长 k_eff）、`test_hub.py` 扩展（delivered_at/TTL）、`test_coslight_learned.py`（候选集构建、渗透率子集、无连接车辆失效）。

### 6.3 明确不动

- SUMO 路网/需求/仿真核心、backend、frontend、`main` 分支、预注册 v1.1 的已冻结阈值/种子/统计规程。

### 6.4 训练/评估执行配置对齐（v1.2 冻结决策）

- 现状（2026-08-06 核对）：`parallel_train.py:243` 与 `evaluate.py:105` 的 `SimulationConfig.step_length` 均硬编码 `0.05`；coslight 评估未显式设置 `ai_frame_interval_seconds`（session 默认 0.5），而预注册 v1.1 要求评估统一 step 0.1 / `ai_frame_interval_seconds=1.0`。
- 冻结决策：**VRC 训练与结构门控评估统一 `step_length = 0.1`、`ai_frame_interval_seconds = 1.0`**，避免训练/评估动力学不一致（分布偏移风险）。
- 实现要求：
  1. `parallel_train.py` 新增 `--step-length`（默认 0.05，保持历史命令可复现）与 `--ai-frame-interval`（默认 1.0），传入训练 worker 的 `SimulationConfig`；VRC 训练命令显式传 `--step-length 0.1 --ai-frame-interval 1.0`。
  2. `evaluate.py` 新增 `--step-length`（默认 0.05）与 `--ai-frame-interval`（默认 1.0，预注册 2b 要求所有方法显式 1.0），传入 `_simulation_config`；VRC 评估命令显式传 `--step-length 0.1 --ai-frame-interval 1.0`。
  3. 实际生效值写入 manifest（预注册 5 的 `V2X config hash` 与 M0 项 2b）。
- 该决策只新增参数化与 VRC 命令默认值，不改任何既有命令的隐含行为（历史命令不传新参数时行为不变）；后续若要让 `--step-length` 默认值整体改为 0.1，须版本化修订。


## 7. 验证与测试（冻结）

1. **NoCollab 数值等价单测**：`C_i(t)=∅` 的输出与“仅自身输入”的同一 checkpoint 输出逐元素相等（容差 1e-6）。
2. **防旁路单测**：对任意 `j ∉ {i} ∪ C_i(t)`，扰动 `obs_j` 不改变 `i` 的 logits（数值验证 + 梯度归零验证）。
3. **渗透率子集单测**：`capability_seed` 采样与预注册 1.1 哈希公式逐字一致；无连接车辆路口消息 `valid=false`。
4. **TTL/新鲜度单测**：`age ≥ 10.0` → 移出候选集；`age_norm` 编码正确且 5.1 s 与 9.9 s 消息特征可区分；`delivery_delay_norm` 正确；发布相位/首条消息时刻与 manifest 一致；冷启动 `C_i(t)=∅` → `z^collab=0`。
5. **变长 k_eff 单测**：`|C_i(t)| ∈ {0,1,5,19}` 均不崩、聚合语义正确。
6. **α 扫描脚本**：输出 §4 的 7 项指标表（含 `prior_flip_rate`）+ 选 α 结论 + 结构门禁判定；结果进 Step A 报告。

## 8. 风险与对策

| 风险 | 对策 |
|---|---|
| Top-K 退化成全局状态通信 / 全 agent 混合造成旁路 | 结构分离：actor 编码恒为 `use_local_actor_encoder=True`（逐 agent，不经 transformer）+ Top-K 输入严格为 `C_i(t)` 消息集（2.1 禁止全局邻居 attention）+ 扰动单测（§2.4/§7） |
| “渗透率改变候选集合”在交叉口级消息下不成立 | 已冻结为“渗透率改内容 + 无连接车辆时消息失效”（§2.1）；若实现中发现更合理语义，须版本化修订 |
| α 扫描全部 FAIL | Step A FAIL → 重开门禁（§4/§5），禁止静默放宽 |
| 训练成本：hub 接线后训练吞吐下降、8 seeds 开发集有限 | 开发集仅做结构/α 决策；最终只在 Step B 模型上跑一次 77501-77510 |
| SPaT payload 扩展与既有 schema 冲突 | 只改 `algorithms/v2x/protocol.py` 内 payload；后端协议不变 |
| 观察间隔/step 对帧间差分指标敏感 | 已由预注册 v1.1 统一 `ai_frame_interval_seconds=1.0`、step 0.1 |
| 候选不足 K 的批处理复杂度 | 变长聚合实现 + 单测（§6.2/§7） |

## 9. 与预注册 spec 的衔接

- 本 spec 冻结 NoCollab 的 tensor 级载体（预注册 1.2 的“具体 tensor 名称在方案 3 技术 spec 中落定”在本文件 §1/§2.5 完成）。
- 本 spec 的 git hash 写入预注册 manifest 的 `technical-route spec hash`（预注册 §5）。
- Step B 模型与最终 `K`、最终 `α` 在开发阶段结束后冻结，随 manifest 记录；此后任何改动走版本化修订。
- 本 spec 的修订同样必须版本化；禁止“实现时发现”式静默修改。

## 10. 修订记录

| 日期 | 决策 |
|---|---|
| 2026-08-06 | **v1.1 评审修订**：候选集收紧为三条件公式（delivered ∧ age<TTL ∧ quality>0）并禁止全局邻居 attention；消息输入冻结为 `[encoded_state, age_norm, delivery_delay_norm]` + validity_mask（TTL 硬过滤 + 新鲜度软特征）；α 选择增加 `prior_flip_rate ≥ 0.05` 稳定性条款；TTL 绑定时间粒度（step 0.1 / 观测间隔 1.0 / 周期 5 s）、发布相位与冷启动规则 |
| 2026-08-06 | v1 冻结：学习型 Top-K 协作载体；C_i(t) 定义；TTL=10 s；K=5 开发默认；α 扫描 {1.0,0.5,0.3,0.1} 取最大通过值；Step A（ideal-delivery 同接口）→ Step B（真实 V2X）两阶段；只有 Step B 进最终门禁；NoCollab 在 Top-K 聚合前置空候选；V2X rule engine 仅 SHADOW；防旁路结构分离（本地分支仅自身、协作分支仅 Hub 消息） |
