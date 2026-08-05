# Cooperative MAPPO-v1.1-AS 20 路口配对短训报告

## 结论

`cooperative_joint_owner_conditioned_v1` 已按计划实现并完成三组 20 路口、
8-worker、ep32 的配对短训。它修正了旧 `cooperative_joint_v1` 对整个 joint
state 只输出一个 team value 的问题，为每个 owner 路口输出
`V_i(s_global, o_i, id_i)` 并计算独立 GAE。

训练链健康，但增强方案不通过晋级门槛：旅行时间和已完成车辆平均等待显著改善，
吞吐没有显著优势；平均队列、油耗和未完成车辆等待显著恶化。按预先批准的
hard stop，冻结该分支，不启动 ep160 或其他长训。代码和 checkpoint 保留为可复现
的 Cooperative MAPPO 基线及负结果。

## 固定实验设计

| 项目 | 配置 |
|---|---|
| baseline | `cooperative_joint_v1` |
| candidate | `cooperative_joint_owner_conditioned_v1` |
| Actor | 共享、只读本路口 observation / phase features / action mask |
| reward | `shared_team`，v5a raw reward 先跨路口取均值、再 clip |
| Critic | 20 路口 global state；candidate 额外以 owner local obs 与 owner id 条件化 |
| Actor / Critic init seed | 42 / 43 |
| 路口、worker、周期 | 20 TLS、8 worker、15 s 决策周期 |
| 每组训练量 | 32 episode、每 episode 300 s、4 个同步 generation |
| period | `off_peak` |
| 训练 seed | 95711–95742；95811–95842；95911–95942 |
| held-out 评估 seed | 66711–66718；66811–66818；66911–66918 |
| 评估 | 确定性 Actor、8 worker、300 s；不更新参数 |

旧/新两侧除 Critic value 语义外保持相同 Actor、奖励、状态、动作空间、mask、
PPO 超参数、采样量和评价口径。三个训练 seed 范围和三个评估 seed 范围完全不重叠。

## 工程与训练链验证

- 三组旧/新训练均为 32/32 episode、generation 4；每个 generation 都是 8/8
  worker 完整批次。
- 所有批次 `dropped_pending=0`，rollout value replay error 约 `1e-7`；没有用
  partial batch 更新。
- 每批 160 个 joint states。旧 v1 每批 160 个共享 Critic 输入；v1.1-AS 以一次
  batched forward 形成 3,200 个 `(joint state, owner)` Critic 输入。
- v1.1-AS 最后一批总体 explained variance 约 0.97，per-agent explained variance
  约 0.20。说明 owner-conditioned Critic 确实生效，但总体回报拟合好不能推出
  Actor advantage 足以改善交通控制。
- 三组评估均 8/8 完整，六项正式指标均无缺失；没有把缺失数据填成 0。

## 三组正式指标

下表是 candidate − baseline；旅行时间、等待、队列、延迟、油耗越低越好，吞吐越高
越好。

| 训练组 | 旅行时间 s | 已完成等待 s | 队列 veh | 吞吐 veh/h | 油耗 L/100km | all waiting s |
|---|---:|---:|---:|---:|---:|---:|
| 95711 | -7.0125 | -0.5413 | +0.0300 | +10.5 | +0.1925 | +1,726.1 |
| 95811 | -3.7525 | -3.3475 | +0.0038 | -48.0 | +0.0838 | +511.3 |
| 95911 | -3.9188 | -0.4538 | +0.1488 | +24.0 | +1.0575 | +8,671.0 |

第 95911 组出现最明显的指标张力：完成车辆更快、到达车辆略多，但终点网络 waiting
约从 550–566 增至 5,441–6,528。该组 v1.1-AS 评估还观察到一条 SUMO junction
collision 警告；报告保留此安全风险，不以效率指标覆盖。

## 24 个 held-out seed 合并结果

对每个 seed 先计算 candidate − baseline，再对 24 个差值汇总；95% CI 为固定随机种子
`20260804`、10,000 次 bootstrap 的均值区间。

| 指标 | baseline 均值 | candidate 均值 | 配对均值差 | bootstrap 95% CI | 判读 |
|---|---:|---:|---:|---:|---|
| 平均旅行时间 s | 101.2158 | 96.3213 | -4.8946 | [-5.5208, -4.3104] | 改善 |
| 平均等待时间 s | 11.5125 | 10.0650 | -1.4475 | [-2.0146, -0.9308] | 完成车辆改善 |
| 平均队列 veh | 0.1058 | 0.1667 | +0.0608 | [+0.0363, +0.0867] | 显著恶化 |
| 吞吐量 veh/h | 828.5 | 824.0 | -4.5 | [-17.5, +8.0] | 无优势 |
| 决策延迟 ms | 17.0932 | 17.2958 | +0.2027 | [-0.5489, +0.9596] | 无显著差异 |
| 油耗 L/100km | 13.9704 | 14.4150 | +0.4446 | [+0.2767, +0.6312] | 显著恶化 |

扩展指标同样不支持晋级：到达数均值差 `-0.375`，95% CI
`[-1.458, +0.625]`；未完成车辆 waiting 增加 `3,738.9 s`，95% CI
`[2,393.5, 5,208.7]`；all-traffic waiting 增加 `3,636.2 s`，95% CI
`[2,237.9, 5,088.2]`。终点 waiting snapshot 增加 `2,070.4 s`，95% CI
`[1,168.4, 2,998.3]`。

## 判定与归因

本实验使用共享团队 reward，已经满足 Cooperative MAPPO 的核心 cooperative objective，
因此不能再用“局部 reward 不是 MAPPO”解释失败。结论是：论文语义对齐后的
owner-conditioned centralized Critic 在本项目中能改变并改善部分完成车辆指标，但在
300 s 短窗口内把等待转移给大量未完成车辆，同时恶化队列和油耗，未产生稳定吞吐优势。

可能机制按证据强弱排列：

1. 正式平均等待只来自完成 trip，而短窗口末端仍有约 765–772 辆未完成车辆；单看
   completed-trip 指标会产生幸存者偏差。
2. 共享 Actor 仍让 20 个 owner-specific advantage 通过同一参数集合耦合；owner 条件化
   修正了 value 语义，但不保证梯度在异构路口间一致。
3. 每个 generation 只有约 160 个 unique joint states；全局状态维度和 owner 数增加后，
   Critic 输入数增加不等于独立 joint-state 多样性增加。

据此执行 hard stop：不再增加 worker、不调 Actor/奖励/状态/PPO 超参数、不跑 ep160。
若未来重启，应先修正长时域/未完成车辆评价与安全告警口径，再提出单变量实验；不能用
更长训练直接覆盖当前负结果。

## 已知 SUMO 现象

所有训练和评估均持续出现 `demo_19` / TLS 891 缺少 green link index 7 的上游警告，
并伴随急刹车警告；第 95911 组 candidate 评估另出现一条 junction collision。按项目约束
未修改路网、routes、tlLogic、交通需求或上游控制代码。
