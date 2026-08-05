# CityPulse Cooperative MAPPO-v1 纠偏设计

**状态：** 待用户书面确认  
**日期：** 2026-08-03  
**目标工作树：** `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo`  
**目标分支：** `codex/mappo-v1`

## 1. 结论与动机

Yu et al. (2022) 研究的 cooperative MAPPO 建立在 shared reward 的 DEC-POMDP 上：所有智能体共同最大化同一个团队回报；Actor 分散执行，Critic 在训练期使用全局信息。论文也明确说明其 MAPPO 与 IPPO 均处于 agents share a common reward 的合作环境。

参考：<https://proceedings.neurips.cc/paper_files/paper/2022/file/9c1535a02f0ce079433344e14d910597-Paper-Datasets_and_Benchmarks.pdf>

当前 CityPulse 实现的数据链为：

```text
local reward_i -> per-agent GAE_i -> advantage_i -> V_i(global state, owner_i)
```

它应重新归类为 **CC-IPPO（centralized-critic IPPO with individual local rewards）**，不能作为 vanilla MAPPO 的验证结果。现有短训只证明“给局部奖励 IPPO 增加全局 Critic 没有带来收益”，不能证明 cooperative MAPPO 不如 IPPO。

本设计建立新的 faithful cooperative MAPPO 数据链：

```text
20 个同步 action sample
        +
一个 shared team reward
        +
一个 global team value V(s)
        -> 一次 joint GAE
        -> 同一 joint advantage 广播给 20 个 Actor sample
```

## 2. 现场审计与适用边界

### 2.1 已确认的同步事实

- SUMO session 每 5 秒提交一个包含全部受控路口的 Protocol-v2 observation。
- MAPPO 动作周期仍为 15 秒。
- 当前路网的黄灯加全红为 3 秒或 5 秒，短于 15 秒动作周期。
- 既有 20 路口、8 worker 短训中，3200 条 transition 对应 160 个 unique joint state，复用因子严格为 20；`dropped_pending=0`。

这说明当前路网正常运行时20路口保持同步，不需要修改 SUMO、路网、routes、tlLogic、交通需求或上游控制器。

### 2.2 当前缺口

当前 controller 仍按路口独立维护 eligibility、reward accumulator、pending transition 和 finish；batch builder 也只按 agent 分组做 GAE。同步只是运行现象，不是代码合同。

因此 shared reward 不能通过“训练前把20个局部 clipped reward 再平均”实现。必须先增加原子 joint-step 协调层，验证每一步恰好包含全部20个路口。

### 2.3 硬失败条件

以下任一情况使整个 worker rollout 无效，不能进入 on-policy 更新：

- 某个联合边界仅部分路口 eligible；
- joint step 缺失或重复 agent；
- 20条 sample 的 decision time、window、global state 或 generation 不一致；
- 任一路口 requested phase 未正确 applied；
- 任一路口 transition 缺后继观测；
- 同组 team reward、terminal 或 truncated 不一致；
- worker 报错、存在 unresolved pending 或不完整 joint group。

## 3. 算法合同

### 3.1 Actor

Actor 完整保留 IPPO v8：

- 输入仅为本路口 132 维 local observation；
- 11维候选相位语义；
- ETA 0–15秒、15–30秒双桶；
- 本地 action mask；
- 共享 `CandidateActor` 参数；
- 15秒动作周期、最小绿灯和最大绿灯不变；
- 推理路径不得构造或读取 centralized state。

faithful MAPPO-v1 使用随机初始化。IPPO ep160 初始化只能作为单独的 `MAPPO-IPPO-init` 迁移实验。

### 3.2 Shared team reward

每个路口仍用 v5a 物理归一化组件产生未裁剪局部值：

\[
r^{raw}_{i,t} = -0.60D_{i,t} + 0.20F^{safe}_{i,t}
                  -0.15B_{i,t} + 0.05H_{i,t}.
\]

一个完整 joint window 内必须收齐固定 intersection order 的20份结果，然后计算：

\[
r^{raw,team}_t = \frac{1}{20}\sum_{i=1}^{20} r^{raw}_{i,t},
\qquad
r^{team}_t = \operatorname{clip}(r^{raw,team}_t,-3,1).
\]

约束：

- 必须先平均 `raw_reward`，再统一 clip 一次；
- 不允许平均已经分别裁剪的 local reward；
- 同一个 `r_team` 广播到 joint step 的20个 Actor sample；
- `TeamRewardResult` 保存 team raw/reward、聚合组件、逐路口 raw diagnostics、窗口起止、observed seconds 和 schema；
- 任一路口缺失、重复或窗口长度不一致时拒绝 finalize。

这样保留 v5a 的组件、权重和物理归一化，仅把奖励作用域从 individual 改为 cooperative team。

### 3.3 Centralized Critic

faithful MAPPO-v1 使用 agent-agnostic team value：

\[
V_\phi(s_t^{global}) \rightarrow \mathbb{R}.
\]

- 输入为按固定路口顺序组织的20×132 centralized state 与有效 mask；
- 输出与 owner agent 无关，同一 global state 只产生一个 value；
- Critic 的目标是 shared team return，不再预测局部 `V_i`；
- Actor API 和梯度路径中不存在 global state；
- 旧 `AgentConditionedCritic` 仅用于读取/解释 legacy CC-IPPO，不进入新 MAPPO 路径。

Local-critic cooperative IPPO 对照使用相同规模的 Critic encoder/head，但 context 来源只允许 owner local observation。Global-context MAPPO 使用20路口 pool。两侧逐张量形状和参数量必须完全一致，训练前运行断言。

### 3.4 Joint transition 与执行对齐

引入原子 `JointTransition`：

```text
JointTransition
├── joint_step_id
├── policy_generation
├── global_state / next_global_state
├── team_value / next_team_value
├── team_reward / team_raw_reward
├── reward_window_start_s / reward_window_end_s
├── terminated / truncated
└── agent_samples[20]
    ├── agent_index
    ├── local_obs / phase_features / action_mask
    ├── action / old_log_prob
    ├── requested_phase / applied_phase
    └── decision_time_s / applied_time_s
```

执行顺序：

1. 在统一15秒边界一次性计算20个路口 eligibility。
2. 只有20个全部 eligible 才生成 joint request；部分 eligible 立即使 worker invalid。
3. 为20个路口分别保存 requested action、local Actor input 和相同 global state。
4. 后续 Protocol 帧继续观察 reward components，并分别确认 requested phase 已实际 applied。
5. 到下一联合边界时，只有20个 applied 对齐全部确认后，才原子 finalize 上一个 joint step。
6. 汇总20份 raw v5a 结果，形成一个 team reward。
7. 一次性形成 `JointTransition`；不能在循环中逐路口提交部分 transition。

奖励窗口仍保持现有 IPPO 语义：从 request decision time 到下一联合 decision time，包含 clearance；但 requested/applied 不一致的 action 永远不能形成训练样本。

### 3.5 GAE、terminal 与 truncated

faithful MAPPO（`shared_team + global`）按 `joint_step_id` 排序后，只对 joint timeline 计算一次：

\[
\delta_t = r_t^{team} + \gamma V(s_{t+1}) - V(s_t),
\qquad
A_t = \delta_t + \gamma\lambda A_{t+1}.
\]

- true terminal：`next_value=0`，不 bootstrap；
- time-limit truncated：使用 `next_team_value` bootstrap，但 GAE trace 不跨 episode；
- 同一 `A_t` 和 return 广播给该 joint step 的20个 Actor sample；
- advantage normalization 保持现有 PPO 口径，但对 joint advantages 归一化后再广播，不能把同一值重复20次后影响统计权重；
- finish 时20个 agent 必须一起 terminal 或一起 truncated；不完整末步整组丢弃，并将 worker 标记不可训练。

`shared_team + local` 的 cooperative IPPO 对照使用同一个 team reward，但每个路口只能用本地 baseline `V_i(o_i)`，因此按 agent 分别计算 GAE。它与 MAPPO 之间唯一的算法差异仍是 Critic 可见信息及其自然产生的 baseline；不得把局部 reward 引回该对照。

## 4. 四组对照与命名

| Reward scope | Critic scope | 正确名称 | 目的 |
|---|---|---|---|
| local individual | local | IPPO v8 local-reward control | 原始基线 |
| local individual | global | CC-IPPO | 保留当前 centralized-critic 消融 |
| shared team | local | cooperative IPPO | 单独检验 shared reward |
| shared team | global | cooperative MAPPO | faithful MAPPO 主实验 |

只有最后一组可以在本项目报告中称为 vanilla/cooperative MAPPO。

先前 `MAPPO-v1/v2`、Phase 11–14 和 factorial 结果原地保留，不修改 checkpoint payload、不移动文件、不破坏 SHA256。新增 sidecar legacy index 给出旧路径、旧名称、正确语义标签、seed、配置与哈希。旧 hard stop 只适用于 CC-IPPO 系列，不能冻结新的 cooperative MAPPO。

## 5. 配置与 checkpoint

新增并纳入 configuration signature：

- `algorithm_variant`
- `reward_scope = local | shared_team`
- `team_reward_schema`
- `reward_aggregation = mean_raw_then_clip`
- `reward_clip_stage = after_team_aggregation`
- `critic_target_scope = local_return | team_return`
- `joint_step_schema`

checkpoint format 升级，并继续保存模型、两个 optimizer、RNG、episode、policy generation、状态/action schema、训练 seed 范围、period、worker 数、episode duration 和关键 PPO 配置。

- 新 MAPPO checkpoint 必须声明 `shared_team + team_return + joint schema`；
- local/shared schema 不一致时在启动 SUMO 前失败；
- legacy checkpoint 默认归类为 `cc_ippo_local_reward_v1`，只能在兼容路径读取；
- vanilla cooperative MAPPO 禁止从旧 local-reward Critic/optimizer resume。

## 6. TDD 验证顺序

1. `TeamRewardAggregator`：20份 raw mean 后单次 clip、缺失/重复/窗口错配拒绝。
2. Actor 隔离：推理签名无 global 输入，改变其他路口状态不改变本 Actor logits。
3. Team Critic：改变远端路口改变 value；同一 global state 不因 owner 改变 value。
4. Joint coordinator：部分 eligible、缺 agent、重复 agent、applied mismatch 全部拒绝。
5. Joint GAE：只计算一次并广播；terminal/truncated 手算验证。
6. Policy generation：任一 worker 或 joint group 不完整则中心 learner 不更新。
7. Checkpoint：完整 round-trip；reward/objective/joint schema 不兼容时预启动失败。
8. 现有 IPPO、评价和 MAPPO 回归测试全部通过。
9. 4路口、1 worker、120秒 smoke，只验证执行链。
10. 20路口、8 worker、120秒 smoke，验证严格 joint reuse=20、无 partial joint step。
11. 同 seed 的四组短训；训练 seed 与评估 seed严格不重叠。

未完成第10步前不开始配对短训；未汇报短训结果并获得允许前不启动全量长训练。

## 7. 方案比较与取舍

### 方案 A：原子同步 cooperative MAPPO（采用）

复用现有全局时钟，在 MAPPO 层把现场同步提升为硬不变量。优点是 shared reward、joint action、joint GAE 和 global value 语义清晰，且不改上游；代价是任何 partial eligibility 都必须整 worker 失败。

### 方案 B：异步/SMDP shared-reward PPO（不作为 vanilla MAPPO）

继续每路口独立 transition，把全局即时奖励积分到不同长度窗口。改动较小，但各 agent 窗口和折扣不一致，需要 duration-aware discount，不能用严格 vanilla MAPPO 名称。

### 方案 C：直接使用全网评价 KPI 作为 reward（暂不采用）

可直接优化总等待、总延误和吞吐，但同时改变 v5a 公式、尺度和 credit assignment，无法与 IPPO v8 做最小变量比较。只在 cooperative MAPPO 基础链健康后作为单独奖励实验。

## 8. 不在本轮范围内

- 不修改 Actor 结构、residual head、奖励权重或 PPO 超参数；
- 不继续旧 residual/context factorial；
- 不使用 IPPO ep160 初始化做 vanilla MAPPO；
- 不修改 SUMO 路网、routes、tlLogic、需求或上游控制；
- 不提交、不推送、不上传 GitHub；
- 不启动长训练。

## 9. 完成标准

只有同时满足以下条件，才能称实现了 CityPulse cooperative MAPPO-v1：

- 每个训练 joint step 恰好包含全部20个 agent；
- 20个 agent 使用完全相同的 team reward 和 joint advantage；
- Critic 只拟合 global team return；
- Actor 推理只读本地输入；
- requested phase 与 applied phase 全部对齐；
- terminal/truncated、bootstrap、policy generation 和 checkpoint 恢复测试通过；
- 4路口及20路口 smoke 无 partial joint step；
- 报告把缺失指标写为 N/A，并明确区分 IPPO、CC-IPPO、cooperative IPPO 与 cooperative MAPPO。
