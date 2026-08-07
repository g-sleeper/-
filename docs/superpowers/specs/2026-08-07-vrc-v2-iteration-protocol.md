# VRC v2 迭代协议（开发集，2026-08-07）

> 状态：已确认（用户 2026-08-07 同意）。由 M0 开发集彩排结果触发。
> 本 spec 是方案 3 v2 阶段的版本化决策记录与迭代协议；已冻结统计 spec
> （2026-08-06-vrc-preregistration-design.md）中的门禁数值不变，仅新增
> 口径/定位/比较范围决策。

## 0. 背景（已确认事实；来源：M0 dev rehearsal，commit e4386cf）

- M0 = fail，唯一阻塞：fuel 四查 unit_conversion_only=false
  （残差 0.2877% ≈ 500 mL / 174,037 mL）；wiring / schema / exposure /
  observer 1s 全部 pass。
- fuel 根因：per-vehicle 路径按 observer 1s 采样做 piecewise 积分；
  finish totals 为 SUMO tripinfo 事件级求和。两条路径采样机制不同，
  不能视为同一口径。
- dev 集（66501–66508，M = all_waiting / departed）：
  senior 16.015（锚点）、NoCollab 18.003、VRC Full 22.501。
  VRC Full vs senior：0/8 胜，中位相对劣化 −40.9%；
  VRC Full vs NoCollab：mean diff +4.50s（协作净损失）。
- 二级门禁（dev，VRC vs senior）：travel time pass；
  queue / throughput / unfinished / end waiting / end queue fail；
  fuel INVALID；safety pass。
- final.pt sha256 = bfd3c99a4cffc36d1cb2ac695620d16aa4f44df32a325eebbdec0b1765267817（未变）。
- argmax_flip=0.4047、probe_topk_churn=0.5685 来自 Step B 结构门禁 probe
  （alpha=1.0，无 real V2X 配置），不是本次 real-V2X dev 运行；
  本次 dev 运行未开 probe log，缺少路口/相位/Top-K/age 级诊断数据。

## 1. 决策 D-2026-08-07-01：fuel 正式口径 = TripInfo 事件级 totals

- 所有方法（fixed / senior / ippo_v8_ep160 / mappo_cooperative_ep160 /
  vrc_full / vrc_nocollab）统一使用事件级 totals 作为 fuel_intensity
  来源；不再使用 observer 1s 采样的 per-vehicle 积分路径。
- 已核实：5/6 方法行级 fuel_mg 已等于事件级 totals；IPPO 缺 totals，
  需补采集。
- 保持冻结门禁 +0.05 L/100km；是否适用需在统一口径重算后验证，
  不得在审计前预设。
- provenance 更新：fuel_intensity_l_per_100km →
  tripinfo_fuel_totals（事件级）。
- M0 不得自行改阈值；本决策即版本化依据。

## 2. 决策 D-2026-08-07-02：final.pt 降级为诊断基线

- algorithms/coslight/runs/vrc/step_b/final.pt 保留（sha256 不变），
  定位改为 Step B 第一版失败候选与诊断基线，不再作为最终评估候选。
- 本决策已版本化记录；后续如需恢复或产生新候选，须单独版本化决策。

## 3. 决策 D-2026-08-07-03：开发迭代比较协议（三线）

- 开发迭代阶段只评估三条线：VRC Full、NoCollab、senior MaxPressure（锚点）。
- Full vs NoCollab：协作因果贡献（必须保留，预注册 NoCollab H1 冻结）。
- Full vs senior：整体竞争力。
- IPPO、MAPPO、fixed：推迟到最终评估前再跑（预注册最终评估仍需
  全 6 方法；锚点选择已冻结为 senior，不受影响）。
- shuffle-message、ideal-delivery 等诊断消融按需启用，不进入常规迭代。

## 4. 下一步执行顺序（均只使用开发集 66501–66508；最终集 77501–77510 禁止运行）

1. fuel 统一实现：metrics/collector 改 fuel_intensity 来源为 totals +
   tripinfo distance；补 IPPO totals；输出 distance 字段。
2. 合并重跑三线（Full / NoCollab / senior，8 seeds），同时开启
   --vrc-probe-log；重跑 fuel 四查（1 seed 同轨迹双解释）。
3. 重跑 fuel M0 → 清除 INVALID（期望 M0 pass 或明确 fail 原因）。
4. 诊断：Full vs NoCollab vs shuffle vs ideal + 训练-评估协议一致性
   检查 + NoCollab-vs-senior 差距归因；用 probe 数据回答
   路口/相位/Top-K/age/churn 问题。
5. 根据证据设计并训练方案 3 v2；开发集门禁通过后再考虑最终集。

## 5. 约束

- 只改 algorithms/ 与 docs/superpowers/；simulation/、backend/ 只读。
- 不修改已冻结门禁数值/种子/bootstrap 参数/统计方向。
- 每步独立 commit，工作树保持干净。

## 6. 诊断结果（2026-08-07，real-V2X probe，commit 15f0db7）

### 6.1 已确认事实（probe 证据，8 seeds × 20 决策点）

- 信号联合决策间隔 `JOINT_DECISION_INTERVAL = 15.0`（controller.py），
  决策点 5,20,35,…,290（probe 每决策点记录一次）。
- Full vs NoCollab argmax flip rate = **50.84%**（3200 个 agent-决策），
  即协作介入改变一半以上决策；demo_19/20 达 0.81/0.76。
- 每个决策时刻 fresh SPaT 的归一化 age ≈ **0.985–0.991**（TTL=10s），
  age>0.9 占比 100% → 决策时看到的消息恒为 ~9.9s 前生成。
- 投递延迟正常（mean 10ms / max 15ms，对应冻结 100±50ms），
  问题不在延迟而在**消息到达与决策的时序**。
- 候选集合：t=0（首个决策点）无任何候选；其余时刻平均 16.4/19 候选
  （基础设施节点间全可达，渗透率只影响消息内容质量，符合已冻结语义）。

### 6.2 根因（wiring，非算法）

`controller.step()` 顺序为：`_step_impl`（信号决策，15s 网格）
→ `_vrc_step`（`hub.ingest_step`：先 advance 投递旧消息，再发布新 SPaT）。
SPaT 每 5s 发布（on_step 5s 网格），但决策在投递之前执行 →
**每次决策看到的都是 10s 前生成的消息**（恰好错过最近两个 5s 周期）。
冻结 spec §1.1 要求 SPaT=5s 周期的新鲜度收益在决策时刻从未实现
（有效观察周期 ≈ 15s、相位偏移 10s）。

训练（step_b，vrc real 同配置）同样受影响：模型学习到的协作基于
陈旧邻居状态 → 协作 logits 由过时信息驱动 → 动作翻转近半且性能下降。
这解释了 Full < NoCollab（协作净损失 +4.50s M），但**不解释**
NoCollab < senior（-12%），后者需单独归因（模型策略 vs MaxPressure）。

### 6.3 下一步（v2，按序）

1. **修复投递时序（P0）**：让 `policy_tensors` 在决策前看到最新已投递
   消息（决策前 advance/ingest，或把 `_vrc_step` 拆为决策前 ingest +
   决策后 ingest_actions）；修复后重跑三线 dev（同 8 seeds）验证
   age 分布变为 ≤5s、argmax flip 与 Full-vs-NoCollab 表现。
2. **probe 增强**：记录 Top-K 选择 id（当前 probe 只有 candidate_mask/
   message 张量，无选择结果）→ 才能测选择 churn 与车流相关性。
3. **消融**（修复后）：ideal-delivery 与 shuffle-message，区分
   "陈旧消息" 与 "协作机制本身"。
4. **NoCollab-vs-senior 归因**：动作级对比（模型压力先验权重、
   决策频率 15s vs MaxPressure 5s）单独立项。
5. 在以上证据后重训方案 3 v2；开发集门禁通过前不跑最终集。

## 7. 修复投递时序（2026-08-07，commit b250b24）+ v3 验证

### 7.1 修复内容（P0，单变量：只改环境时序，不动结构/超参/alpha）

- `controller.step()` 顺序改为：`_vrc_pre_step`（决策前 ingest/advance，
  投递到期 SPaT）→ `_step_impl`（决策，policy_tensors 读到最新已投递消息）
  → `_v2x_step` → `_vrc_post_step`（决策后在同一 frame 消费 actions）。
- `LearnedV2XBridge.on_step` 拆为 `pre_step`（advance+发布，返回最新
  step frame）与 `post_step`（ingest_actions）；`on_step` 保留为兼容入口。
- TDD：桥级测试断言 pre_step(20) 后 policy_tensors 看到 age≈0.49
  （修复前先决策后 ingest 为 0.99）；controller 测试断言
  pre_step → step_impl → post_step 顺序。全量 `pytest algorithms` 793 passed。

### 7.2 v3 验证结果（同 8 dev seeds，旧 final.pt 即 OOD 模型，修复后环境）

probe（`diagnosis_v3.json`，seeds 66501–66508）：

- 决策时刻 fresh SPaT 归一化 age：mean **0.5104**，age>0.9 占比 **4.08%**
  （v2 修复前 ≈0.99、占比 100%）；投递延迟 mean 10ms / max 15ms（冻结预算内）。
- Full vs NoCollab argmax flip rate：**49.03%**（v2 为 50.84%，基本不变——
  旧模型按陈旧消息训练，翻转行为是协作强度本身，不是新鲜度造成的）。
- 候选集合：mean 17.6/19，zero-candidate agent-steps 42（首决策点 20 路口 + 后续）。

交通对照（M=网络平均等待，8 seeds mean；旧模型在修复后环境 = OOD）：

| 线 | v2 waiting | v3 waiting | v3 arrived | v3 halting |
| --- | --- | --- | --- | --- |
| senior（锚点） | 197.1 | 197.1 | 77.6 | 12.8 |
| VRC Full | 2016.7 | **2423.2** | 70.1 | 42.3 |
| NoCollab | 426.3 | 426.3 | 74.3 | 22.8 |

- 修复后 Full 反而更差（2016.7 → 2423.2）：旧模型训练时只见过
  age≈0.99 的陈旧 SPaT，现在推理输入变为 age≈0.51 的新鲜 SPaT → OOD，
  协作 logits 对新鲜状态的映射是错的。NoCollab / senior 不变（无 hub 或
  无协作，不受时序影响）。
- 结论：**环境修复单独不能救旧模型，必须重训 Step B-v2**
  （同结构、同超参、同 alpha=1.0，单变量 = 修复后的时序）。

### 7.3 决策 D-2026-08-07-04：重训 Step B-v2

- 配置与 step_b 完全相同（200 episodes、300s、workers 8、20 路口、
  off_peak、traffic seeds 43..242、paired comm seeds、top-k 5、
  alpha=1.0、real 配置、warm start stage1_local_v16.../final.pt），
  唯一变量为修复后的投递时序。
- 输出：`algorithms/coslight/runs/vrc/step_b_v2/final.pt`。
- 重训后走三线 dev 门禁（Full vs NoCollab、vs senior、二级门禁）；
  **不跑最终集**。若重训后 Full 仍 < NoCollab，再进入方案 3 v3
  （协作 gate/β(t)、Top-K churn、ideal/shuffle 消融），不提前调 alpha。

## 8. Step B-v2 重训结果（2026-08-07，commit 82a6451 之后）

### 8.1 已执行

- 重训 Step B-v2：`algorithms/coslight/runs/vrc/step_b_v2/final.pt`
  （sha256 `a37879d9...`，与旧 final.pt `bfd3c99a...` 不同）。
  200 episodes、300s、workers 8、20 路口、off_peak、traffic seeds 43..242、
  paired comm seeds、top-k 5、alpha=1.0、real 配置、warm start
  stage1 V16；唯一变量 = 投递时序修复（b250b24）。
- 注：首次启动因 ssh 会话软 limit `ulimit -n=1024` 触发
  `OSError: Too many open files`（第二批种子失败）；加 `ulimit -n 1048576`
  后重训完成（06:31）。
- 重训后三线 dev 评估（v4，同 8 seeds）：senior / Full / NoCollab，
  Full/NoCollab 开启 `--vrc-probe-log`。

### 8.2 v4 probe（`diagnosis_v4.json`）

- 决策时刻 fresh SPaT age mean **0.5106**、age>0.9 占比 **4.12%**
  （与 v3 一致，修复后的环境在重训模型下保持新鲜）；
  投递延迟 mean 10ms / max 15ms。
- Full vs NoCollab argmax flip rate **47.94%**（v2 50.8% / v3 49.0%），
  协作仍改变近半决策。

### 8.3 v4 交通结果（M = all_waiting/departed，8 seeds 中位）

| 线 | v2 M | v3 M | v4 M（重训后） |
| --- | --- | --- | --- |
| senior（锚点） | 16.015 | 16.025 | 16.025 |
| NoCollab | 18.003 | 17.67 | 17.666 |
| VRC Full | 22.501 | ~24（waiting 口径 2423） | **21.707** |

- Full vs senior：**0/8**；Full vs NoCollab：**0/8**。
- 修复+重训使 Full 从 M≈22.5 改善到 **21.7**（约 −3.5%），
  但协作仍净有害：Full 比 NoCollab 差 **+4.04s M**，比 senior 差 **+5.68s M**。
- 结论：**投递时序修复是必要但不充分条件**。模型学会利用新鲜消息后
  协作仍然大幅降性能 → 问题在协作机制本身（α=1.0 过强、Top-K 选择、
  无 gate/β(t)），不是陈旧消息。

### 8.4 决策 D-2026-08-07-05：Step B-v2 不通过，进入方案 3 v3 机制诊断

- 按 §7.3 预注册规则：**不调 alpha**（α∈{1.0,0.5,0.3,0.1} 不在此阶段扫）。
- v3 候选机制（按优先级，需先写技术 spec 再实现）：
  1. 协作 residual gate `β_i(t) ∈ [0,1]`：根据消息质量/新鲜度/需求相关性
     学习协作权重，接近 0 初始化；
  2. Top-K churn 控制（选择平滑/最短保持时间；K=2/3 与 5 的 dev 比较）；
  3. ideal-delivery 与 shuffle-message 消融（区分"机制本身"与"消息内容"）。
- 在此之前，NoCollab-vs-senior 归因（§6.3 第 4 项）单独立项，
  不阻塞 v3 机制工作。
- 二级门禁（travel time/queue/throughput/unfinished/fuel/safety）本轮未重跑：
  H1 主指标 Full 0/8 vs senior 已决定性 FAIL，迭代按协议停止在门禁处。

## 9. Step B-v3（方案 3 结构修正 + 决策节拍 dt5，2026-08-07）

### 9.1 已确认事实（结构违规，离线 probe 证据）

- **方案 3 v1.2 §1/§2.4 结构违规**：`_actor_logits` 把 `collaborator_context`
  拼进 `actor_context`，协作上下文同时进入本地 `phase_actor_head`/`actor_head`
  （`z^local` 计算图），违反冻结设计 `z^collab = collab_bias(collab_ctx)[a]`
  与 "delivered 协作者信息不进入 z^local 的计算图"（scheme3 v1.2 §1）。
- 离线分解（`step_b_v2/final.pt` × `probe_full_dt5`，8 dev seeds × 600
  agent-决策，`diagnose_vrc_collab_scope.py`）：
  - legacy 泄漏（ctx 经相位头对 Full−NoCollab logit 差值的贡献）：
    pooled mean|·| = **0.510**（seed 66501 = 0.448）；
  - 纯 `collab_bias` 贡献 pooled mean|·| = **0.230**；
  - 修复后（`use_phase_collab_context=False`）：Full−NoCollab delta 与
    `collab_bias(ctx)−collab_bias(0)` 逐元素一致（max diff 2.4e-7，
    float32 噪声）→ 本地头逐位一致；
  - 离线重算与线上 rollout 动作一致率 = **1.000**（`recorded_match_rate_legacy`）
    → 分解忠实，可复现。

### 9.2 决策 D-2026-08-07-06：结构修正 phase_collab_scope=local（commit b07d53e）

- 实现：`COSLIGHT_PHASE_COLLAB_SCOPE`（`collab`|`local`）env 与 CLI
  `--phase-collab-scope`；`use_phase_collab_context=False` 时相位头上下文
  置零，协作只经 `collab_bias`；checkpoint 记录
  `model_config.phase_collab_scope`；旧 checkpoint 缺字段默认 `collab`
  （历史结果可复现）。
- 语义：`local` = 冻结方案 3 v1.2 语义；`collab` = 历史实现（仅复现用）。
- 测试：`test_controller.py` 新增 4 项（local 精确限制 / 默认 legacy /
  env 覆盖 / checkpoint 往返）；`pytest algorithms` **803 passed**。

### 9.3 决策 D-2026-08-07-07：Step B-v3 采用 `COSLIGHT_JOINT_DECISION_INTERVAL=10.0`（有效决策节拍 10 s；2026-08-07 修订）

- 初始提议为 `env=5.0`（意图对齐 senior 5 s 回调节拍）。训练启动后立即
  暴露问题：**env=5.0 不可训练**——`ingest_parallel_rollouts` 要求每条
  transition 时长与 `_joint_decision_interval()` 严格一致（atol 1e-3），
  而实际决策点间隔约 10 s（SUMO 黄+全红过渡约 5 s + 最小绿灯 5 s；
  dt5 评估 probe 实测决策点为 5,15,25,…,295，即 10 s 间隔），
  5.0 ≠ 10.0 → `ValueError`。
- 修订：**`env=10.0`**。此时实际决策点间隔 = 10 s（与 dt5 评估 probe 完全
  一致），且 transition 时长 = 10.0 == `_joint_decision_interval()`，
  通过 PPO horizon 校验。**训练与评估必须使用同一 env=10.0**，避免
  训练/评估节拍不一致（分布偏移）。
- 证据（8 dev seeds，step_b_v2 checkpoint，评估，有效节拍均 10 s）：
  - NoCollab：waiting 约 238–283 s、arrived 75–76，远优于 dt15
    （waiting 约 410–464 s、arrived ~74）；
  - Full（legacy 结构）仍差（waiting 约 1834–2286 s），但该 Full 是
    legacy 训练+推理（泄漏污染），**不能作为 local 结构的判据**；
  - senior MaxPressure 锚点回调节拍 5 s（实测有效节拍受 SUMO 过渡与
    最小绿灯约束，与 VRC dt10 同量级）。
- 说明（诚实口径）：预注册只冻结 step 0.1 / `ai_frame_interval_seconds=1.0`，
  未冻结决策间隔 → 本决策为版本化配置决策，不触碰冻结门禁数值/种子/
  统计规程。
- Step B-v3 训练配置 = Step B-v2 全部配置 + `--phase-collab-scope local`
  + env `COSLIGHT_JOINT_DECISION_INTERVAL=10.0`；输出
  `algorithms/coslight/runs/vrc/step_b_v3/final.pt`；warm start 同
  `stage1_local_v16_curriculum600_ppo1_ep12/final.pt`。
- 命名约定：本迭代产物统一用 `_dt10` 后缀（有效节拍 10 s）；先前
  `probe_*_dt5` 目录保留为历史证据（其有效节拍同样是 10 s）。

### 9.4 下一步

1. 训练 Step B-v3（见 9.3），完成后三线 dev 评估（Full / NoCollab /
   senior，`COSLIGHT_JOINT_DECISION_INTERVAL=10.0`、`--phase-collab-scope
   local`、开 probe；脚本 `algorithms/evaluation/run_vrc_dev_three_line.sh`）。
2. 判主指标 M（Full vs senior、Full vs NoCollab）与二级门禁（燃油等）。
3. 若 Full 仍 < NoCollab / senior，进入方案 3 v3 机制（协作 residual gate
   β(t)、Top-K churn 平滑、K=2/3 vs 5 dev 比较），不提前调 alpha。

## 10. Step B-v3 评估结果与方案 3 v3 机制技术 spec（决策 D-2026-08-07-08）

### 10.1 Step B-v3 三线 dev 结果（8 dev seeds，dt10，local scope，probe 开）

- M（waiting/departed，pooled）：VRC Full **18.22** / NoCollab **16.49** /
  senior MaxPressure **16.02**。
- Full vs senior：**0/8**（ratio 1.138）；Full vs NoCollab：**0/8**
  （ratio 1.105）；NoCollab vs senior：**0/8**（ratio 1.029）。
- 主指标 H1 决定性 FAIL → 按 §7.3 停在门禁处，进入方案 3 v3 机制。
- 证据文件：`algorithms/evaluation/runs/vrc_m0_dev/raw_*_dt10.json`、
  `probe_step_b_v3_*_dt10/`、`diagnose_step_b_v3_dt10.json`、
  `collab_scope_offline_v3_dt10.json`。

### 10.2 v3 probe 诊断结论（机制本身，不是陈旧消息）

- 投递时序修复生效：决策时刻 fresh SPaT age mean=0.511（TTL 10 s →
  约 5.1 s），age>0.9 占比 4.2%；投递延迟 mean/max=0.010/0.015 s。
- 离线分解（`diagnose_vrc_collab_scope.py` × v3 checkpoint）：
  - `delta_local == collab_bias(ctx)−collab_bias(0)` 逐元素成立
    （max diff 0.0）→ local scope 结构修复可靠；
  - pure collab_bias 同轨迹 argmax 翻转率 **25.4%**；跨轨迹
    Full vs NoCollab 翻转率 **40.3%**；
  - collab_bias pooled mean|Δ|=**0.350** logits。
- **Top-K 选择 churn（eval，deterministic argmax）= 99.1%**：每 10 s
  决策几乎必换协作集合；每个路口在 8 seeds×30 steps 内几乎遍历全部
  19 个候选。→ 协作 context 近似随机子集，collab_bias 把随机 context
  映射成随机相位扰动，翻转 25–40% 动作 → 净有害。
- 结论：freshness 已修复、结构已修复，剩余问题在协作机制本身 →
  按 §8.4 优先级 1 实现 **learned collaboration residual gate β_i(t)**。

### 10.3 机制 spec：协作 residual gate β_i(t) ∈ [0,1]

- 结构（与冻结主结构一致，仅新增 β 项）：

  z_{i,a} = z^local_{i,a} + α·z^pressure_{i,a} + β_i(t)·z^collab_{i,a}

  z^collab 仍只来自 `collab_bias(selected_ctx)`；β_i(t) 为 per-agent、
  per-decision 标量，由 `collab_gate` MLP 输出经 sigmoid 得到。

- gate 输入（协议 §8.4 "消息质量/新鲜度/需求相关性"）：
  `cat(encoded_i, collaborator_context_i, aux_i)`，其中
  `aux_i = [selected_age_mean, selected_delay_mean, selected_coverage,
  candidate_frac]`（age/delay 已按 TTL 归一化到 [0,1]）。
- 初始化：`collab_gate` 末层 weight=0、bias=-4.0 → β≈σ(−4)=0.018，
  训练起点几乎等同 NoCollab（"先守住好本地策略，再按需放开协作"）。
- 旧 checkpoint（format_version ≤ 18）加载后 `use_collab_gate=False`
  → β≡1.0，行为与历史逐位一致；新 checkpoint 在 model_config 记录
  `collab_gate: on|off`，format_version 升到 **19**。
- `_actor_logits` 新增可选参数 `collaborator_gate_aux`；当
  `use_collab_gate=True` 时缺省即抛错（防止离线重算与线上 rollout
  静默不一致，维持 `recorded_match_rate=1.0` 的可复现约束）。
- 环境变量/CLI：`COSLIGHT_COLLAB_GATE=on|off`（controller 覆盖）；
  `parallel_train.py --collab-gate on|off`（默认 off）。
- 训练/评估配置（Step B-v4）：全部同 Step B-v3 + `--collab-gate on` +
  `COSLIGHT_JOINT_DECISION_INTERVAL=10.0`；**`--resume step_b_v3/final.pt`**
  （`--warm-start` 只接受 format 16 的 V16 checkpoint；v3 是 format 18，
  原生续训路径即 `--resume`，保留 v3 已训练 local 策略与 collab_bias，
  gate 以 ≈0.018 起点叠加其上）。
- 测试：新增 gate 单元测试（init≈0.018 / off 时 identity / on 时
  aux 必填 / checkpoint 往返 / NoCollab 精确零 bias）；`pytest algorithms`
  全绿后才训练。

## 11. Step B-v4 训练启动修复（决策 D-2026-08-07-09）

- v4 训练 = v3 全部配置 + `--collab-gate on`，resume 自 v3 final.pt 兼容
  init checkpoint。启动后连续三次在第一 batch 崩溃，均为 gate 接入遗漏：
  1. `_probe_policy` 在 `use_collab_gate=True` 时未传 `collaborator_gate_aux`
     → `ValueError`（commit c7d4a32 修复；新增
     test_probe_policy_gate_on_requires_and_uses_aux）。
  2. `_probe_topology_policy` 同类问题（commit 8dfd494 修复；同一测试扩展
     覆盖 topology probe）。
  3. 修复后 PPO 首次 `_actor_optimizer.step()` 报 Adam 状态形状不匹配
     （exp_avg (64,136) vs grad (64,132)）：按 v3 参数索引搬运 optimizer
     state 的 init checkpoint 在插入 gate 参数后索引错位，不能沿用。
- 决定：init checkpoint 改为**全新 optimizer state**（model 权重仍为 v3
  final + 新 gate 参数近零初始化），Adam 一阶/二阶矩清零。§10.3 warm-start
  规则本就建议重置优化器状态，避免旧 prior 主导；此决定为版本化配置决策，
  不触碰冻结门禁/种子/统计规程。
- 产物：`step_b_v4/init.pt`（新，含空 Adam state）；旧错位版本保留为
  `step_b_v4/init_v1_broken_opt.pt` 供审计。
- 验证：load_state_dict 无 missing/unexpected；actor 组 [53,1] 与 critic
  组加载后 forward/backward/step 均通过；`pytest algorithms` 813 passed。
- 训练启动后 batch 级进展正常（BATCH2/3 OK，~110 s/batch，25 batch ≈ 46 min）。

## 12. Step B-v4 评估结果：gate 机制 FAIL + 归因（决策 D-2026-08-07-10）

### 12.1 三线 dev 结果（8 dev seeds，dt10，local scope，gate on）

- M（waiting/departed，pooled）：VRC Full **17.99** / NoCollab **16.67** /
  senior MaxPressure **16.02**（v3：18.22 / 16.49 / 16.02）。
- Full vs senior：**0/8**（中位比 1.111）；Full vs NoCollab：**0/8**
  （中位比 1.074）；NoCollab vs senior：**0/8**（中位比 1.043）。
- 主指标 H1 决定性 FAIL。gate 使 Full 从 v3 18.22 → 17.99（−2.5%），
  但协作仍净有害（Full − NoCollab = +1.33s M）。
- 证据：`raw_vrc_step_b_v4_{full,nocollab}_dt10.json`、
  `diagnose_step_b_v4_dt10.json`、`gate_report_step_b_v4_dt10.json`、
  `collab_scope_offline_v4_dt10.json`。

### 12.2 probe / gate 诊断（8 seeds）

- 新鲜度与结构保持正常：age mean 0.511、age>0.9 占比 4.2%、投递延迟
  10/15 ms、candidate 17.65/19。
- Full vs NoCollab argmax flip = **0.362**（v3 0.403；gate 仅降 4pp）。
- 离线 gate 报告六项结构门禁全 pass；probe_topk_churn = **0.486**（仍高）。
- 离线分解：collab_bias 原始 |Δ| mean = **5.64**（v3 为 0.35，放大 16×）；
  legacy_leak 出现（gate on 时 local 恒等式不再成立，工具语义待更新）。

### 12.3 归因：gate 无法约束协作，因为 collab_bias 无界

- 直接测 gate 输出（v4 checkpoint × full probe，4758 个有效决策）：
  β mean=0.072、median=0.063、p25/p75=0.043/0.086、**frac>0.5=0.0000**、
  frac<0.1=0.846；β 与 age/coverage/candidate_frac 相关性 ≈ 0。
- 有效协作幅值 = β × collab_bias ≈ 0.072 × 5.64 ≈ **0.41 logits**，
  与 v3 的 0.35 同量级 → 模型把 β 压低、把 collab_bias 放大，等价恢复
  原协作强度。学习型 gate 不能作为协作贡献的界，除非对 collab_bias
  加正则/范数约束或改变输出尺度。
- 结论：优先级 1 机制（residual gate）实现正确但**不能解决协作有害**。
  根因仍是 Top-K churn（0.49）把近似随机子集映射成相位扰动；
  下一步按 §8.4 优先级 2（Top-K 选择平滑/最短保持）与优先级 3
  （K=2/3 dev 比较），并用 shuffle/ideal 消融区分"消息内容"与"机制"。

## 13. Step B-v4 消融裁决 + Step B-v5 机制 spec（决策 D-2026-08-07-11）

### 13.1 消融证据（v4 final.pt × 8 dev seeds，dt10，gate on，probe 开）

- **shuffle-message 消融无效**：`--vrc-mode shuffle` 下 policy 输入
  （message_features/age/delay/collaborators）确实改变（maxabs diff 348），
  但 **Full vs shuffle 的 8 seeds × 600 决策动作翻转率 = 0.0000**；
  M pooled 与 Full 逐位相同（17.993473715651135）。
- **ideal-delivery 消融**：无延迟/无丢包（age=0）仅改变 6.4% 动作
  （Full vs ideal flip = 0.0635），M pooled 17.956 ≈ Full 17.993。
- 对照：Full vs NoCollab flip = 0.362（协作整体影响）。
- 离线逐层验证（`vrc_offline_invariance.py`，v4 checkpoint）：
  内容置换后 Top-K **选中索引改变**（如 full [7,9,4,6,2] vs sh
  [15,9,7,2,4]），但 `selected_collaborator_context` 输出 **逐位相同**
  （maxabs ≤ 5e-7）→ collab_bias / gate / bias×gate 全部不变。

### 13.2 根因（已确认，非推测）

1. `selected_collaborator_context` 对选中消息做 **mean pooling**，且
   消息表示不携带**来源身份**（发送者 ID 被丢弃）→ context 对
   "哪条内容来自哪个路口" 完全不变。
2. Top-K 评分 = target·source(msg)，target 对候选 j 恒定 → 排序只决定
   "选哪 K 条内容"，置换内容后选中的**内容多重集合**不变 → mean 不变。
3. 因此协作信号退化为"我 delivered 集中 K 条最优消息的平均编码"这一
   信息贫乏的 blob；churn（0.49）只是让该 blob 随时间随机变化，产生
   36% 动作翻转与净伤害。**churn 平滑/K 比较（§8.4 优先级 2/3）无法
   让协作变得有用**——它只能降低一个无信息信号的方差。

### 13.3 Step B-v5 机制（版本化决策；不触碰冻结门禁/种子/统计规程）

- 外层冻结结构不变：z = z^local + α·z^pressure + β_i(t)·z^collab；
  z^collab = collab_bias(collab_ctx)[a]；候选集 = delivered set；
  NoCollab 语义（C=∅ → 零 context/零 bias）不变。
- **修改 collab_ctx 的内部表示**（原 spec 未冻结内部聚合方式）：
  1. **来源身份嵌入** `source_id_embed`：每条消息编码后加上发送路口
     的 learnable embedding（真实 V2X 消息携带 sender ID，属合法消息
     内容），使 context 不再对内容↔来源置换不变；
  2. **目标感知注意力池化**：用 target_projection(encoded) 作 query、
     source_projection(msg_repr) 作 key、value_projection(msg_repr)
     作 value，在**已选 Top-K 集合内**做 softmax 加权求和（权重与
     选择分数同源），取代 mean pooling。
- 新增参数：`source_id_embed.weight`、`value_projection.{weight,bias}`
  （加入 NEW_VRC_PARAMS 容差集，V16–V19 warm-start 兼容）。
- **checkpoint format 19 → 20**：`model_config.collab_encoder =
  attention_pooling_v1`；format ≤19 的 checkpoint 加载后保持原 mean
  pooling（旧产物可复现）。
- **v5 init 规则**：权重基底 = v4 final.pt（保留 local/pressure/msg_
  encoder/Top-K 学习）；**collab_bias 重新零初始化、collab_gate 重置为
  近零 init（sigmoid(-4)）**，移除 v4 失败运行点（bias|Δ|=5.64 ↔
  β≈0.07 的再归一化配对）；新模块随机初始化；**optimizer state 全新**
  （同 v4 纪律）。产物 `step_b_v5/init.pt`（format 20，空 Adam state）。
- 训练配置 = v4 全部配置（dt10 / local / real V2X / gate on / K=5 /
  200 episodes / 8 workers），`--resume step_b_v5/init.pt`。
- 测试：新增 4 项（shuffle 不变性对比、空选择零 context、v20
  roundtrip、v19 保持 mean pooling）；`pytest algorithms` 817 passed。

### 13.4 预期与判据

- 若 v5 协作仍无正收益：验证 context 是否真的 target-aware 且
  id 被使用（gate report / collab_scope 工具需适配 v20 语义）；
  再按 §8.4 优先级 2/3 加 churn 平滑或 K 比较，仍不改 α/门禁。
- 若 Full 在 dev 集三线（Full/NoCollab/senior）通过结构门禁且 M
  改善方向正确，才进入预注册门禁流水线；**最终集 77501–77510 仍禁止
  运行**。
