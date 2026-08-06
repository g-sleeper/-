# CoSLight VRC 方案 3 — Step B 交接说明（HANDOFF）

> 生成：2026-08-07（CST） · 代码基线：`feature/rl`（截至本提交）
> 作用域：本计划只做 VRC 方案 3 的 Step B 冻结与 M0 前置；**不包含最终评估（77501–77510）**。

## 1. 冻结工件（Step B 出口）

| 工件 | 路径 | 值/说明 |
|---|---|---|
| Step B checkpoint | `algorithms/coslight/runs/vrc/step_b/final.pt` | sha256 `bfd3c99a4cffc36d1cb2ac695620d16aa4f44df32a325eebbdec0b1765267817` |
| α（pressure prior scale） | `step_b_freeze.json` | `1.0`（Step A α 扫描中通过结构门禁的最大 α；real 门禁同样 PASS） |
| K（Top-K） | `step_b_freeze.json` | `5`（预注册冻结） |
| V2X 配置 | `training_manifest.json` / `step_b_freeze.json` | pen 0.6；延迟 100±50 ms；丢包 5%；周期 5 s；TTL 10 s；配对 comm seed = traffic_seed + 1_000_000（代表 seed 1_066_501） |
| V2X config hash | `step_b_freeze.json` | `sha256:b22468dadc32547c324b557ce…`（逐 seed hash 见 manifest note） |
| 结构门禁报告（Step B, real） | `runs/vrc/step_b/gate_report.json` | 6 项全 PASS（argmax_flip=0.405、mean_kl=0.107、…） |
| 结构门禁报告（Step A, ideal） | `runs/vrc/step_a/gate_report.json` | 6 项全 PASS |
| 时序/候选审计 | `runs/vrc/step_b/timing_audit.json` | 8 seeds pass；\|C_i(t)\| mean≈16.5 |
| 训练 manifest | `runs/vrc/step_b/training_manifest.json` | episodes=200、wall=2746.0 s、25/25 batch OK |
| M0 集成审计 | `runs/vrc/step_b/integration_audit.json` | **8/8 pass**，overall=pass |
| 评估报告（开发集，real） | `runs/vrc/step_b/eval.json` | 8/8 seeds complete，配对 comm seeds 正确 |

## 2. 最终评估前置条件（开始 77501–77510 之前必须全部满足）

- [ ] `algorithms/evaluation/preregistration_vrc.py` 就绪（预注册 M0 工作流；本计划只完成其前置：evaluate 入口、NoCollab 模式、结构门禁/时序审计/集成审计脚本）。
- [ ] `metrics.py` 的 all-departed（未完成车辆等待）口径提交落地（防幸存者偏差）。
- [ ] 安全 exposure（passage 定义与计数边界）补齐；缺失时安全门禁记 `INVALID`，不得记作通过。
- [ ] 最终评估**只跑一次**，10 个 held-out seeds（1042–1942 对应配对，或按预注册 1.1 冻结定义）；代码、模型、阈值全部冻结后运行。
- [ ] worktree `repository_dirty=false`；本步骤后不再改代码/阈值。
- [ ] 同一比较必须配对交通 seed 与 V2X 通信 seed（`--v2x-paired-seeds`，comm seed = traffic_seed + 1_000_000）。

## 3. 本计划未完成/未承诺项（交给 M0/最终评估阶段）

- 最终主指标（网络平均等待）成功判定（7/10 + Wilcoxon p<0.05 + 中位改善 ≥5%）。
- 非劣门禁（行程时间/排队/燃油/吞吐/未完成等待/端末积压/安全）最终判定。
- 锚点（anchor）选择与最终 manifest 正式生成。
- `preregistration_vrc.py` 本体、`metrics.py` all-departed、exposure 补齐（其他组/后续工作流）。

## 4. 已知遗留（不阻塞本计划出口）

- nocollab 训练 `torch.autograd.grad` 对常数 loss 报错：仅影响 `--vrc-mode nocollab` 的**训练**路径；Step B real 训练与 NoCollab 评估不受影响。
- `act` 的 `candidate_mask` 未 tile batch>1：当前评估/训练路径 batch=1，不触发。
