# Cooperative MAPPO-v1 ep160 Baseline Report

Date: 2026-08-04

## 结论

本次 `cooperative_joint_v1` 已按固定预算完成 160 episode，可作为一个可复现的 MAPPO/RL 基线保存。

- MAPPO **显著超过 Fixed**：行程、等待、队列、吞吐、燃油及全过程累计指标全部改善。
- MAPPO **没有整体超过生产 IPPO v8**：仅已完成车辆平均行程时间更短；等待、队列、吞吐、燃油、到达数和全过程累计等待/timeLoss 均更差。
- MAPPO 与项目 MaxPressure 是混合结果：行程时间和全过程累计等待更好，但吞吐、到达数和燃油更差，因此不能称为整体超过。
- MAPPO **没有超过学姐 MaxPressure**：除已完成车辆行程时间外，其余核心交通/能耗指标均明显更差。
- 因此，“继续训练到 ep160”完成了基线刻画，但没有推翻 ep32 的 hard-stop 研发判断，也没有证明 centralized Critic 给当前共享 Actor 带来收益。

## 算法身份与训练谱系

该模型是 faithful cooperative MAPPO，不是把 IPPO checkpoint 改名：

| 项目 | 配置 |
|---|---|
| 算法 | `cooperative_mappo` / `cooperative_joint_v1` |
| Actor | 共享参数、每路口仅使用本地 observation、分散执行 |
| Critic | 20 路口全局状态、集中训练 |
| Reward | `shared_team` |
| Critic target | `team_return` |
| Joint schema | `synchronized_all_intersections_v1` |
| Central state schema | `centralized_local_obs_pool_v1` |
| 决策周期 | 15 s |
| Episode | 160 × 300 s |
| Worker | 8，同步采样、中心 learner 更新 |
| 初始化 | Actor seed 42，Critic seed 43，随机初始化 |
| 训练 seed | 95501–95660 |
| Policy generation | 20 |

ep0–32 是随机初始化的同一条 vanilla MAPPO 训练；ep32–160 从该 MAPPO checkpoint 完整恢复继续训练。没有使用 IPPO ep160 权重，因此不是 `MAPPO-IPPO-init` 迁移实验。

20 个 generation 均以完整 8-worker 批次更新。续训阶段每批有 160 个同步 joint windows、160 个 unique global Critic inputs，所有批次均为 8/8 worker 成功，`dropped_pending_count=0`。最终 generation 的 Critic explained variance 从 0.4692 更新到 0.5792，但 advantage absolute mean 已降到 0.0101；这说明 Critic 能拟合 team return，不等同于能为共享 Actor 提供更有效的 credit assignment。

## 统一评测协议

五种方法使用完全相同的全新留出 seed：`66501–66508`。

- 20 路口，`off_peak`，300 s，SUMO step 0.05 s；
- 每种方法 8 个 episode，最多 8 worker；
- MAPPO 与 IPPO 为 deterministic Actor；
- Fixed、项目 MaxPressure、学姐 MaxPressure 使用同一评价器复评；
- 所有 40 个 episode 均完成，无失败数据；
- 训练和评估 seed 不重叠；
- 缺失安全指标保留为 N/A，未填充为 0。

生产 IPPO 使用 `algorithms/ippo/models/ippo_v8_20tls_ep160.pt`；其文件哈希与 `best_ep160` 和 run 目录的 final ep160 一致。项目 MaxPressure 是固定的 historical CoSLight density-pressure controller；学姐 MaxPressure 固定在 Git commit `2df19c3ac3bda831d1dbec3a5c2f50f216f4b652`、blob `56374ee198f70c70e85aaf10b0bd5ffc1d6969a0`。

## 六项主指标

下表为 8 个配对 seed 的均值 ± 总体标准差。

| 方法 | 行程时间↓ | 等待时间↓ | 队列↓ | 吞吐↑ | 决策延迟↓ | 燃油↓ |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 102.77 ± 0.29 s | 16.16 ± 0.25 s | 0.220 ± 0.000 | 744.0 ± 0.0 veh/h | N/A | 14.679 ± 0.021 L/100km |
| MAPPO ep160 | **96.14 ± 0.65 s** | 11.04 ± 0.52 s | 0.090 ± 0.000 | 831.0 ± 5.2 veh/h | 9.567 ± 0.963 ms | 13.876 ± 0.017 L/100km |
| 项目 MaxPressure | 100.92 ± 0.56 s | 10.59 ± 0.42 s | 0.094 ± 0.005 | 886.5 ± 4.0 veh/h | **1.874 ± 0.038 ms** | 13.838 ± 0.011 L/100km |
| IPPO v8 ep160 | 100.93 ± 0.96 s | 8.76 ± 0.42 s | 0.080 ± 0.000 | 907.5 ± 5.8 veh/h | 9.576 ± 0.343 ms | 13.816 ± 0.015 L/100km |
| 学姐 MaxPressure | 101.03 ± 1.02 s | **7.79 ± 0.56 s** | **0.055 ± 0.005** | **934.5 ± 7.2 veh/h** | 2.718 ± 0.027 ms | **13.618 ± 0.010 L/100km** |

MAPPO 的行程时间最短，但它只完成 69.25 辆，学姐 MaxPressure 完成 77.88 辆。300 s 截断下，低吞吐会改变“已完成车辆”样本，因此不能只凭行程时间判定 MAPPO 最优。

## 截断诊断

| 方法 | 到达车辆↑ | 全过程累计等待↓ | 全过程累计 timeLoss↓ |
|---|---:|---:|---:|
| Fixed | 62.00 ± 0.00 | 23132.68 ± 45.13 s | 32347.39 ± 68.36 s |
| MAPPO ep160 | 69.25 ± 0.43 | 15680.52 ± 80.79 s | 24539.74 ± 101.59 s |
| 项目 MaxPressure | 73.88 ± 0.33 | 15892.69 ± 103.62 s | 24641.54 ± 155.01 s |
| IPPO v8 ep160 | 75.63 ± 0.48 | 14833.69 ± 76.84 s | 23567.39 ± 91.07 s |
| 学姐 MaxPressure | **77.88 ± 0.60** | **13360.61 ± 77.37 s** | **22210.81 ± 92.94 s** |

MAPPO 比项目 MaxPressure 的累计等待低 212.18 s，但少到达 4.63 辆；其累计 timeLoss 差值的 95% CI 跨过 0。因此两者不存在“MAPPO 全面获胜”的证据。

## 配对差值

差值定义为 `MAPPO - 对照`。对行程、等待、队列、燃油和累计量，负值更好；对吞吐和到达数，正值更好。95% CI 使用 8 个逐 seed 差值的双侧 t 区间。

| 对照 | 行程时间差 | 等待时间差 | 吞吐差 | 到达数差 | 燃油差 | 累计等待差 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | -6.63 [-7.20,-6.06] s | -5.12 [-5.62,-4.62] s | +87.0 [+82.4,+91.6] veh/h | +7.25 [+6.86,+7.64] | -0.803 [-0.821,-0.784] | -7452 [-7535,-7369] s |
| 项目 MaxPressure | -4.78 [-5.56,-4.00] s | +0.45 [-0.12,+1.02] s | -55.5 [-60.7,-50.3] veh/h | -4.63 [-5.06,-4.19] | +0.039 [+0.021,+0.056] | -212 [-344,-81] s |
| IPPO v8 | -4.79 [-6.08,-3.50] s | +2.28 [+1.62,+2.95] s | -76.5 [-85.7,-67.3] veh/h | -6.38 [-7.14,-5.61] | +0.060 [+0.044,+0.076] | +847 [+720,+974] s |
| 学姐 MaxPressure | -4.89 [-6.03,-3.76] s | +3.25 [+2.58,+3.93] s | -103.5 [-112.7,-94.3] veh/h | -8.63 [-9.39,-7.86] | +0.259 [+0.247,+0.271] | +2320 [+2202,+2438] s |

## 安全和数据可用性

- MAPPO 评测终端至少观察到一次 SUMO `junction collision`；评测器没有把进程日志按 seed 持久化，因此不能可靠归因到具体 seed 或把重复输出当作独立碰撞计数。按项目规则，该现象单列为安全失败，不能忽略。
- Fixed 的两项安全暴露指标可用；MAPPO、IPPO 和两套 MaxPressure 在本次结果中缺少可同口径比较的安全字段，因此统一报告为 N/A，不用 0 替代。
- 路网原有 TLS 891 `Missing green phase` 警告和紧急制动警告仍存在。本次没有修改路网、routes、tlLogic、交通需求或上游控制代码。

## 对 centralized Critic 的解释

1. 这次使用 shared team reward 和 team-return target，算法定义上是真正的 cooperative MAPPO。
2. Centralized Critic 的回报拟合是健康的，但一个共享 team advantage 同时广播给 20 个本地动作，仍缺少“哪个路口动作产生了团队收益”的局部 credit assignment。
3. 每个 generation 只有约 160 个 unique global states；ep160 增加了训练量，但没有改变 joint-state 多样性和 credit-assignment 结构。
4. ep32 的同目标 Local-Critic control 曾显著优于 Global-Critic MAPPO。ep160 与生产 IPPO 的比较又同时包含 reward scope 差异，因此它是端到端基线排名，不是 centralized-Critic-only 因果消融。

因此最稳妥的论文/答辩表述是：faithful cooperative MAPPO 已实现并完成固定训练预算；它超过 Fixed，但没有超过生产 IPPO v8 或强 MaxPressure。当前失败更符合 team reward 下的共享 Actor credit assignment 和 joint-state diversity 限制，而不是 Critic 完全没有学习。

## 工件和完整性

最终 checkpoint：

`algorithms/mappo/runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501/global/cooperative_mappo_ep160.pt`

- 文件 SHA-256：`39775b3e3259d27d3b5061e4a167f79fddc21d7085c63322a561e0abb54e83e2`
- Policy canonical digest：`cd46337668148d7b3a1069a75df56a8f73e4cca1adcd512135c5963c09c78593`
- 完整恢复：通过；模型、两个 optimizer、episode、generation、RNG、schema、训练 seed 和关键配置均恢复。
- 最终文件与 ep160 周期 checkpoint 的文件哈希一致。

结果文件 SHA-256：

- Training diagnostics：`451d10d8a76e5993ff663f697e8ac78659ca31b8347be6ce58bd51522694e4cf`
- MAPPO evaluation：`d564f95e07b76f60b5bd5c54dd0e83e74fe196736523d952c99cc1a4cd7f19b6`
- IPPO evaluation：`0e81f6e1633b36b61bde7dceda7992254efdac10e7849df7c7904dfc370d49ca`
- Fixed/MaxPressure evaluation：`bb1ccf655f55dedd4878d42c636df4ecca5ba2a0def3674fb7b9e0f6d9b80e39`

训练日志中的 `sha256=` 实际调用 `policy_digest(policy)`，因此记录的是参数 canonical digest，而非 checkpoint 文件 SHA-256；两者已在本报告中明确区分。

## 验证与边界

- MAPPO 工作区最新回归：383 passed；compileall、`git diff --check` 通过。
- IPPO-next/MaxPressure 评价链最新回归：88 passed；compileall、`git diff --check` 通过。
- 两套工作区本轮合计重新执行 471 项测试，全部通过。
- 本次只有一个随机初始化训练 run。作为工程基线足够，若要做论文级算法均值，应至少补 3 个独立训练初始化，而不是把 8 个评估 seed 当作 8 次训练。
- 本结论只覆盖 20 路口、off_peak、300 s；不外推到早晚高峰、需求扰动或长时仿真。
- 未 stage、commit、push 或上传 GitHub。
