# VRC 预注册 M0 + 开发集全流程彩排 + 预最终 manifest 冻结 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 完成 VRC 预注册 M0 全流程（统一 schema / exposure / fuel 四查 / 统计脚本），在开发集 `66501–66508` 上彩排 4 个锚点候选 + VRC Full + NoCollab，生成预最终 manifest（`READY_FOR_FINAL` 或 `DEV_BLOCKED`）。不训练、不改方案 3 控制结构、不运行最终集 `77501–77510`。

**Architecture:** 统一 per-run schema 由 `algorithms/evaluation/collector.py` 的 `EvalResult`（扩展末帧快照字段）+ 新增 `unified_schema.py`（归一化/校验/INVALID 判定）实现；4 个评估入口（coslight evaluate / maxpressure_benchmark evaluate / ippo evaluate_ckpt / mappo evaluate_checkpoint）已全部接入 observer + collector，Task A/B 只需扩展与校验。统计与 manifest 由新增 `preregistration_vrc.py` 承担（复用 `algorithms/ippo/gate_stats.py` 的 Wilcoxon/win-rate，新增配对 seed cluster bootstrap）。运行产物统一放 `algorithms/evaluation/runs/vrc_m0_dev/`。

**Tech Stack:** Python 3.10（remote conda env `v2x-ai-py310`）、pytest、numpy（`default_rng`）、SUMO 1.14+（`sumo --version` 实测）、torch（仅加载 checkpoint）。

---

## 0. 全局硬约束（所有执行者必须遵守）

- 只在 `feature/rl` 工作；开始前 `git status` 必须干净。
- 只允许开发种子 `66501–66508`；**禁止运行/探测/引用 `77501–77510`**（spec/plan 文档中的文字提及除外）。
- 不重新训练 VRC/NoCollab；不修改 `algorithms/coslight/runs/vrc/step_b/final.pt`（sha256 `bfd3c99a4cffc36d1cb2ac695620d16aa4f44df32a325eebbdec0b1765267817`）。
- 不修改 controller、Top-K、message encoder、collaboration logits、pressure prior、V2X 候选语义、动作输出。
- 不修改已冻结阈值/种子/bootstrap 参数/统计方向（冻结源：`docs/superpowers/specs/2026-08-06-vrc-preregistration-design.md`）。
- 代码修改仅限 `algorithms/` 与 `docs/superpowers/`；`simulation/`、`backend/` 只读（hash/provenance），不修改。
- M0 只审计/实现，不得根据结果重新校准门槛。
- 任一 mandatory 字段缺失 → `INVALID`，禁止自动回退旧指标。
- TDD：先写失败测试 → 确认失败 → 最小实现 → 通过 → 小提交。
- 每 Task 独立 commit；最终工作树干净。

冻结参考文献（执行前必须阅读）：
1. `docs/superpowers/specs/2026-08-06-vrc-preregistration-design.md`（§1–§7）
2. `docs/superpowers/specs/2026-08-06-coslight-vrc-scheme3-design.md`
3. `algorithms/coslight/runs/vrc/step_b/HANDOFF.md`（runs/ 下，git 跟踪副本在 `runs/vrc/step_b/HANDOFF.md`）
4. `algorithms/coslight/runs/vrc/step_b/step_b_freeze.json`、`training_manifest.json`、`gate_report.json`、`timing_audit.json`、`integration_audit.json`

## 1. 已确认事实（写计划时核对，执行者以代码为准再验证一次）

- IPPO v8 ep160：`algorithms/ippo/runs/v8_full160_pair3_step01/ippo_v8_20tls_ep160.pt` 存在。
- MAPPO cooperative ep160：`algorithms/mappo/runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501_step01/global/cooperative_mappo_ep160.pt` 存在。
- senior MaxPressure：pinned ref `2df19c3ac3bda831d1dbec3a5c2f50f216f4b652`，blob sha256 `1f1db3d96714add6efb53e50453155d3bebe28fe035bd38a716a7cc03c0a0aac`，由 `algorithms/maxpressure_benchmark/__init__.py` 加载。
- `gate_stats.py` 已有 `wilcoxon_one_sided_less` / `win_rate` / `bootstrap_ci`。
- 4 个评估入口均已接 `ai_observer_module="algorithms.evaluation.observer"` + collector + `official_metrics`（IPPO `evaluate_ckpt.py`、MAPPO `evaluate_checkpoint.py`、maxpressure `evaluate.py`、coslight `evaluate.py`）。
- `metrics.py compute_from_tripinfo` 已按 all-departed 口径（completed + truncated unfinished），已提交（`ad7817a`）。
- `safety.py` passage 定义：车辆在相邻帧间 `location.lane_id` 从前一 incoming lane 变为另一 incoming lane 时计数（穿过受控路口）；急刹 = driving_events 累计 onset 计数器差分；同一车辆可多次。

## 2. 文件地图

| 文件 | 责任 | 动作 |
|---|---|---|
| `algorithms/evaluation/collector.py` | `EvalResult` 扩展：`end_waiting_total_s`、`end_queue_veh`、`ai_frame_interval_seconds`、availability/provenance 全字段；末帧快照 | Modify |
| `algorithms/evaluation/unified_schema.py` | per-run 归一化 + mandatory 校验 + INVALID 判定 | Create |
| `algorithms/evaluation/wiring_audit.py` | 6 方法 observer/collector/末帧/间隔接线审计 | Create |
| `algorithms/evaluation/fuel_audit.py` | fuel 四查（同轨迹双解释） | Create |
| `algorithms/evaluation/preregistration_vrc.py` | m0-audit / select-anchor / evaluate-gates / build-manifest / validate-manifest / dev-rehearsal | Create |
| `algorithms/evaluation/test_unified_schema.py` | schema 测试 | Create |
| `algorithms/evaluation/test_wiring_audit.py` | 接线审计测试 | Create |
| `algorithms/evaluation/test_fuel_audit.py` | fuel 四查测试 | Create |
| `algorithms/evaluation/test_preregistration_vrc.py` | 统计/门禁/manifest/硬保护测试 | Create |
| `algorithms/evaluation/test_evaluation.py` | 既有测试（collector 扩展回归） | Modify |
| `algorithms/evaluation/runs/vrc_m0_dev/` | 全部运行产物（git 跟踪 JSON，小文件） | Create |
| `docs/superpowers/plans/2026-08-07-vrc-m0-dev-rehearsal-plan.md` | 本计划 | Create |

## 3. 统一 per-run schema（Task A 数据契约，冻结）

每个方法的每个 seed 输出一个统一 run JSON（顶层字段）：

```json
{
  "method": "fixed|senior|ippo_v8_ep160|mappo_cooperative_ep160|vrc_full|vrc_nocollab",
  "seed": 66501,
  "all_waiting_total_s": 123456.7,
  "unfinished_waiting_total_s": 1234.5,
  "departed_count": 500,
  "end_waiting_total_s": 123456.7,
  "end_queue_veh": 1.23,
  "avg_travel_time_s": 456.7,
  "avg_waiting_time_s": 246.9,
  "avg_queue_length_veh": 3.21,
  "fuel_intensity_l_per_100km": 8.9,
  "arrived_count": 45,
  "simulation_duration_s": 300.0,
  "emergency_braking_event_count": 12,
  "passage_count": 3000,
  "ai_frame_interval_seconds": 1.0,
  "availability": {"all_waiting_total_s": "available", "...": "..."},
  "provenance": {"all_waiting_total_s": "tripinfo_all_departed", "end_queue_veh": "collector_last_observer_frame", "...": "..."},
  "invalid_reasons": []
}
```

规则（冻结）：
1. mandatory 字段 = 上述全部数值字段 + `ai_frame_interval_seconds`；任一 `availability != "available"` 或数值为 None → `unified_schema.normalize` 返回 `INVALID`（`invalid_reasons` 列出全部缺失，禁止部分回退）。
2. `avg_travel_time_s` / `avg_waiting_time_s` = 全部已出发车辆（completed + unfinished）。
3. `departed_count` 与 `trip_records`（tripinfo 总记录数）互检，不一致 → `INVALID`。
4. `end_queue_veh` = 最后一个 observer 帧的受控进口车道平均 halting count（与 `avg_queue_length_veh` 同口径的时序末值）；若 observer 帧缺失/未到仿真结束 → `INVALID`。
5. `end_waiting_total_s` 当前实现 ≡ `all_waiting_total_s`（tripinfo 同一求和），保留并写 provenance `"end_waiting_total_s": "tripinfo_all_departed (== all_waiting_total_s, frozen redundancy)"`，不得伪装成末帧快照。
6. `ai_frame_interval_seconds`：Fixed/senior 记录 observer 采样间隔（1.0）；模型方法记录实际决策帧/观察帧（1.0）；provenance 写 `"observer_interval_s"` 或 `"ai_frame_interval"`。
7. `fuel_intensity_l_per_100km` 缺失（无 emission 输出）→ availability `"missing"`；**不影响 INVALID**（fuel 门禁只在四查通过且数据可用时启用）。
8. 输出统一 JSON 由各评估入口的 `official_metrics`（`EvalResult.to_dict()`）经 `unified_schema.normalize` 生成；`algorithms/evaluation/runs/vrc_m0_dev/runs/<method>_seed<seed>.json`。

## Task 0: 接线审计（P0-2 前置门禁）

**Files:**
- Create: `algorithms/evaluation/wiring_audit.py`
- Test: `algorithms/evaluation/test_wiring_audit.py`
- Output: `algorithms/evaluation/runs/vrc_m0_dev/wiring_audit.json`

- [ ] **Step 1: 写失败测试**：`test_wiring_audit.py` 覆盖 `audit_wiring(repo_root) -> dict`：
  - 对 6 个方法（fixed/senior/ippo_v8_ep160/mappo_cooperative_ep160/vrc_full/vrc_nocollab）断言输出含 `method`、`observer_wired`、`collector_wired`、`official_metrics_wired`、`observer_interval_s`、`end_frame_capable` 字段；
  - 已知断言：coslight/maxpressure/ippo/mappo 入口源码含 `ai_observer_module="algorithms.evaluation.observer"`；`observer_interval_s` 在 maxpressure 为 1.0，IPPO/MAPPO 需检查 `SimulationConfig` 实际值（若源码未显式设置，audit 判 `needs_fix`，测试先按"源码含关键字"通过，待 Task B 修复后改为断言 1.0）。
- [ ] **Step 2: 运行确认失败**：`pytest algorithms/evaluation/test_wiring_audit.py -v`（模块不存在 → FAIL）。
- [ ] **Step 3: 最小实现**：`wiring_audit.py` 只读扫描 4 个评估入口源码 + `simulation/sumo/session.py`（只读）的 `SimulationConfig` 字段，输出矩阵；默认输出路径 `runs/vrc_m0_dev/wiring_audit.json`。
- [ ] **Step 4: 运行通过**：`pytest algorithms/evaluation/test_wiring_audit.py -v` PASS；`python -m algorithms.evaluation.wiring_audit` 生成 JSON。
- [ ] **Step 5: Commit**：`git add algorithms/evaluation/wiring_audit.py algorithms/evaluation/test_wiring_audit.py && git commit -m "feat(eval): vrc m0 wiring audit for observer/collector coverage"`

## Task A: 统一 schema（collector 扩展 + unified_schema.py）

**Files:**
- Modify: `algorithms/evaluation/collector.py`（EvalResult 字段 + 末帧快照 + availability/provenance）
- Modify: `algorithms/evaluation/metrics.py`（如需要，把 EvalResult 新字段映射进 `to_dict`）
- Create: `algorithms/evaluation/unified_schema.py`
- Test: `algorithms/evaluation/test_unified_schema.py`；Modify: `algorithms/evaluation/test_evaluation.py`（回归）
- Output: `algorithms/evaluation/runs/vrc_m0_dev/schema_contract.json`（示例）

- [ ] **Step 1: 写失败测试**：`test_unified_schema.py`：
  1. `normalize` 对完整 dict 返回 `valid=True` 且字段一一对应；
  2. 缺 `end_queue_veh` → `INVALID`，`invalid_reasons` 含该字段；
  3. `departed_count != trip_records` → `INVALID`；
  4. `end_waiting_total_s` provenance 必须是 `"tripinfo_all_departed (== all_waiting_total_s, frozen redundancy)"`；
  5. `avg_travel_time_s` 用全口径样本（含未完成）计算；
  6. 跨方法一致性：构造 6 个方法的完整 dict，`normalize` 全部 `valid=True` 且 schema 键集合相同。
- [ ] **Step 2: 运行确认失败**：`pytest algorithms/evaluation/test_unified_schema.py -v`
- [ ] **Step 3: 最小实现**
  - `unified_schema.py`：`MANDATORY_FIELDS`、`normalize(row: Mapping) -> dict`（含 availability/provenance 组装、INVALID 判定、trip_records 互检）、`schema_keys()`。
  - `collector.py`：`EvalResult` 增加 `end_waiting_total_s`、`end_queue_veh`、`ai_frame_interval_seconds`、`availability`、`provenance`；collector 在 `result()` 时把已记录的 queue 时序末值写入 `end_queue_veh`（provenance `"collector_last_observer_frame"`），`end_waiting_total_s = all_waiting_total_s`（provenance 冻结文案），`ai_frame_interval_seconds` 从 collector 收到的 frame 元数据/`SimulationConfig` 记录（provenance 区分 observer/ai_frame）。
- [ ] **Step 4: 运行通过**：`pytest algorithms/evaluation/test_unified_schema.py algorithms/evaluation/test_evaluation.py -q` PASS。
- [ ] **Step 5: Commit**：`git add algorithms/evaluation/collector.py algorithms/evaluation/metrics.py algorithms/evaluation/unified_schema.py algorithms/evaluation/test_unified_schema.py algorithms/evaluation/test_evaluation.py && git commit -m "feat(eval): unified per-run schema with end-of-sim queue snapshot and availability/provenance"`

## Task B: exposure 统一（急刹 + passage，观察间隔 1.0）

**Files:**
- Modify: `algorithms/evaluation/collector.py` / `algorithms/evaluation/safety.py`（如接线缺口：observer 间隔未 1.0、末帧缺失）
- Modify: `algorithms/ippo/evaluate_ckpt.py`、`algorithms/mappo/evaluate_checkpoint.py`、`algorithms/maxpressure_benchmark/evaluate.py`（仅当 wiring_audit 判 `needs_fix` 时：显式 `observer_interval_s=1.0`，不改变动作语义）
- Test: `algorithms/evaluation/test_evaluation.py` 追加边界测试

- [ ] **Step 1: 写失败测试**：边界测试（在 test_evaluation.py 或新 test_safety_unified.py）：
  - 零 passage（无车辆穿越）→ `passage_count=0`，rate 计算走零分母跳过；
  - 零事件 → `emergency_braking_event_count=0`；
  - 多事件同车（同 vehicle_id 多次 onset 差分）→ 计数为多次，且测试断言报告口径不是"事件车辆占比"；
  - 观察间隔不一致（observer_interval_s != 1.0）→ availability `"na"` 或 `INVALID`；
  - 缺字段（无 driving_events / 无 location）→ `passage_tracking_complete=False` → exposure `INVALID`。
- [ ] **Step 2: 运行确认失败**
- [ ] **Step 3: 最小实现**（按 wiring_audit 结果：若 IPPO/MAPPO/maxpressure 的 observer 间隔已 1.0，则本步只补测试与 raw-count 输出字段；若未 1.0，则显式设置 `observer_interval_s=1.0` 并保持动作语义不变）
- [ ] **Step 4: 运行通过**：`pytest algorithms/evaluation -q` PASS；`pytest algorithms/ippo/test_evaluate_ckpt.py algorithms/mappo/test_evaluate_checkpoint.py algorithms/maxpressure_benchmark/test_evaluate.py -q`（如存在）PASS。
- [ ] **Step 5: Commit**：`git add ... && git commit -m "feat(eval): unify braking/passage exposure at 1.0s observer interval with raw counts"`

## Task C: fuel telemetry 四查（提前到 E/F 前）

**Files:**
- Create: `algorithms/evaluation/fuel_audit.py`
- Test: `algorithms/evaluation/test_fuel_audit.py`
- Output: `algorithms/evaluation/runs/vrc_m0_dev/fuel_audit.json`

- [ ] **Step 1: 写失败测试**：`test_fuel_audit.py`：
  - 构造最小 emission XML（含燃油车辆 + 未完成车辆 + 距离），`fuel_audit.run_four_checks(xml_path, vehicle_type_metadata)` 断言输出四查字段：`status`、`vehicle_set_equal`、`unfinished_included`、`distance_denominator_equal`、`unit_conversion_only`、`numeric_tolerance`、`evidence_files`、`hashes`；
  - 两条解释路径（`protocol_ml` vs `legacy_ml_as_mg`）在同一 XML 上：车辆集合/距离必须相等；单位换算差异仅数值误差（阈值 `numeric_tolerance` 默认相对差 ≤ 1e-6，参数可调）。
- [ ] **Step 2: 运行确认失败**
- [ ] **Step 3: 最小实现**：`fuel_audit.py` 复用 `metrics._parse_emission`（两种 unit）与 `_resolve_fuel_telemetry_unit`；校验车辆集合/未完成包含/距离分母/单位换算；输出版本化 JSON。
- [ ] **Step 4: 生成证据**：跑 1 个开发 seed 的 fixed 评估（300s / 20 路口 / emission 输出，命令见 Task E 模板），把同一 emission XML 路径传给 `fuel_audit.run_four_checks`；`python -m algorithms.evaluation.fuel_audit --emission <xml> --metadata <...> --output runs/vrc_m0_dev/fuel_audit.json`。
- [ ] **Step 5: 运行通过**：`pytest algorithms/evaluation/test_fuel_audit.py -v` PASS；fuel_audit.json `status` 为 `pass` 或 `blocked`（blocked 时停止并报告，不自行改 δ）。
- [ ] **Step 6: Commit**：`git add algorithms/evaluation/fuel_audit.py algorithms/evaluation/test_fuel_audit.py runs/vrc_m0_dev/fuel_audit.json && git commit -m "feat(eval): fuel telemetry four-check audit on same trajectory"`

## Task D: preregistration_vrc.py（统计核心）

**Files:**
- Create: `algorithms/evaluation/preregistration_vrc.py`
- Test: `algorithms/evaluation/test_preregistration_vrc.py`

- [ ] **Step 1: 写失败测试**（覆盖以下契约，逐个 TDD）：
  1. 主指标：per-seed `M=all_waiting/departed`；pooled `Σall_waiting/Σdeparted`；
  2. 锚点选择：4 候选按 pooled 最低；并列（相对差 ≤1e-9）→ 中位数更低；再并列 → 固定顺序 `senior > mappo_cooperative_ep160 > ippo_v8_ep160 > fixed`；
  3. 主 H1：7/10 win-rate、`gate_stats.wilcoxon_one_sided_less` p<0.05、中位相对改善 ≥5%（并列不算胜）；
  4. NoCollab H1：7/10、wilcoxon p<0.05、`mean(VRC−NoCollab) < 0`；
  5. 配对 cluster bootstrap：b=100_000、`np.random.default_rng(20260806)`、重采样单位 seed 对、簇内聚合 RR/RD、UCB95=95% 分位/LCB95=5% 分位；零分母重采样跳过；有效重采样 <90% → `INVALID`；
  6. 二级门禁表（§2.4）：行程时间/排队/燃油/吞吐/未完成等待/端末等待/端末排队；燃油门禁仅当 fuel_audit `pass` 时启用，否则该项 `INVALID`；
  7. 安全两档（§2.5）：θ_B=100/千次；高事件 RR UCB95≤1.10；低事件 RD UCB95≤10/千次；锚点零 → 执行低事件规则；exposure N/A 或 seed 不完整 → `INVALID`；
  8. 端末零锚点绝对门禁（§2.6）：end_queue 锚点 pooled 为零 → UCB95(mean_s endQueue_VRC) ≤ 0.05 veh；end_waiting 锚点零 → UCB95(ΣendW_VRC/Σdep_VRC) ≤ 5.0；
  9. Overall 合取：PASS / FAIL / INVALID 语义与 spec §3 一致（INVALID 不是"不通过也不失败"）；
  10. dev/final mode：`dev_rehearsal` 要求 8/8 有效 seed（66501–66508）；`final` 要求 10/10（77501–77510，本轮禁止运行）；mode 混用报错；
  11. 硬保护：`dev-rehearsal` 传入种子含 `77501–77510` 任意一个 → `SystemExit(2)` + 明确错误；默认参数/通配符不得绕过（`--seeds` 必须显式且 ⊆ 开发集，或用内置 `DEV_SEEDS`）；
  12. 无方差退化：同方法 arrived 恒定 → bootstrap 分布退化点估计仍按规程计算，不报错；
  13. INVALID 传播：任一 mandatory 门禁 INVALID → Overall INVALID。
- [ ] **Step 2: 运行确认失败**（先建文件骨架 + 一个测试，逐个失败→实现→通过，可拆多个小 commit）
- [ ] **Step 3: 最小实现**
  - CLI 子命令：`m0-audit` / `select-anchor` / `evaluate-gates` / `build-manifest` / `validate-manifest` / `dev-rehearsal`；
  - 复用 `algorithms.ippo.gate_stats.wilcoxon_one_sided_less` / `win_rate`（禁止另写）；
  - 配对 cluster bootstrap 新实现（见 §3 spec）；退化单测与 `gate_stats.bootstrap_ci` 区间一致性；
  - 硬保护：`DEV_SEEDS = frozenset(range(66501, 66509))`、`FINAL_SEEDS = frozenset(range(77501, 77511))`；`dev-rehearsal` 只接受显式种子且 ⊆ DEV_SEEDS；发现 FINAL_SEEDS → 拒绝；`final` mode 的 `evaluate-gates` 支持代码路径但 CLI 加 `--allow-final` 显式开关（默认拒绝，本轮不调用）。
- [ ] **Step 4: 运行通过**：`pytest algorithms/evaluation/test_preregistration_vrc.py -v` PASS。
- [ ] **Step 5: Commit**：按子功能拆 2–3 个小 commit（bootstrap+gates / manifest+硬保护）。

## Task E: 重跑 4 个锚点候选（统一口径）

**Files:**
- Output: `algorithms/evaluation/runs/vrc_m0_dev/runs/<method>_seed<seed>.json`（8 seeds × 4 methods）
- Output: `algorithms/evaluation/runs/vrc_m0_dev/selected_anchor.json`
- 辅助：`algorithms/evaluation/collect_dev_runs.py`（可选：把各入口输出归一化到统一 run JSON；若各入口已直接输出 `official_metrics`，则脚本只做 normalize + 汇总）

- [ ] **Step 1: 写失败测试**（若新建 collect_dev_runs.py）：normalize 汇总正确、缺失 → INVALID。
- [ ] **Step 2: 运行固定/senior**：
```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && export PYTHONPATH=/usr/share/sumo/tools && \
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.maxpressure_benchmark.evaluate \
  --methods fixed --seeds 66501 66502 66503 66504 66505 66506 66507 66508 --workers 8 \
  --duration 300 --intersections 20 --period off_peak --step-length 0.1 \
  --output algorithms/evaluation/runs/vrc_m0_dev/raw_fixed.json
# senior 同上，--methods senior
```
- [ ] **Step 3: 运行 IPPO/MAPPO**（命令与 spec §2.7 一致）：
```bash
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python algorithms/ippo/evaluate_ckpt.py \
  algorithms/ippo/runs/v8_full160_pair3_step01/ippo_v8_20tls_ep160.pt \
  --seeds 66501 66502 66503 66504 66505 66506 66507 66508 --duration 300 \
  --action-interval 15 --step-length 0.1 \
  --output algorithms/evaluation/runs/vrc_m0_dev/raw_ippo.json
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python algorithms/mappo/evaluate_checkpoint.py \
  --checkpoint algorithms/mappo/runs/cooperative_mappo_v1/full_baseline_20tls_ep160_seed95501_step01/global/cooperative_mappo_ep160.pt \
  --seeds 66501 66502 66503 66504 66505 66506 66507 66508 --workers 8 --duration 300 \
  --period off_peak --step-length 0.1 --preset xiongan_20 \
  --output algorithms/evaluation/runs/vrc_m0_dev/raw_mappo.json
```
- [ ] **Step 4: 归一化**：`python -m algorithms.evaluation.preregistration_vrc normalize-runs --inputs raw_*.json --out-dir runs/vrc_m0_dev/runs/`（或 collect_dev_runs.py）；8/8 seed × 4 methods 全部 `valid=True`，任一 INVALID → 停下修接线。
- [ ] **Step 5: 选锚点**：`python -m algorithms.evaluation.preregistration_vrc select-anchor --runs-dir runs/vrc_m0_dev/runs/ --methods fixed senior ippo_v8_ep160 mappo_cooperative_ep160 --output runs/vrc_m0_dev/selected_anchor.json`；写入方法 ID、pooled M、per-seed 分布、tie-break 证据。
- [ ] **Step 6: Commit**：`git add algorithms/evaluation/runs/vrc_m0_dev/raw_*.json runs/*.json selected_anchor.json（及辅助脚本）&& git commit -m "feat(eval): dev-set anchor candidates rerun + anchor selection (66501-66508)"`

## Task F: VRC Full + NoCollab（final.pt，dev 集）

**Files:**
- Output: `algorithms/evaluation/runs/vrc_m0_dev/runs/vrc_full_seed<seed>.json`、`.../vrc_nocollab_seed<seed>.json`

- [ ] **Step 1: 运行 Full VRC**（冻结通信参数，`--v2x-paired-seeds`，deterministic argmax）：
```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim && export PYTHONPATH=/usr/share/sumo/tools && \
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.evaluate \
  --methods model --checkpoint algorithms/coslight/runs/vrc/step_b/final.pt \
  --seed 66500 --episodes 8 --workers 8 --duration 300 --period off_peak \
  --intersections 20 --top-k 5 --step-length 0.1 --ai-frame-interval 1.0 \
  --vrc-mode real --v2x-penetration 0.6 --v2x-paired-seeds \
  --v2x-default-latency-ms 100 --v2x-latency-jitter-ms 50 --v2x-drop-rate 0.05 \
  --vrc-ttl-s 10.0 \
  --output algorithms/evaluation/runs/vrc_m0_dev/raw_vrc_full.json
```
- [ ] **Step 2: 运行 NoCollab**（同 checkpoint，不启动通信，不消耗通信随机数）：
```bash
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m algorithms.coslight.evaluate \
  --methods model --checkpoint algorithms/coslight/runs/vrc/step_b/final.pt \
  --seed 66500 --episodes 8 --workers 8 --duration 300 --period off_peak \
  --intersections 20 --top-k 5 --step-length 0.1 --ai-frame-interval 1.0 \
  --vrc-mode nocollab \
  --output algorithms/evaluation/runs/vrc_m0_dev/raw_vrc_nocollab.json
```
- [ ] **Step 3: 归一化 + 校验**：8/8 全 valid；记录每 run 的 `vrc_mode`、comm seeds（Full 应 = seed+1_000_000；NoCollab 无 comm 消耗）、checkpoint hash 一致。
- [ ] **Step 4: Commit**：`git add algorithms/evaluation/runs/vrc_m0_dev/ && git commit -m "feat(eval): dev-set VRC full + nocollab runs (final.pt, 66501-66508)"`

## Task G: 开发集完整彩排报告

**Files:**
- Output: `algorithms/evaluation/runs/vrc_m0_dev/dev_rehearsal_report.json`、`dev_rehearsal_report.md`

- [ ] **Step 1: 实现/复用**：`preregistration_vrc.py dev-rehearsal --runs-dir runs/vrc_m0_dev/runs/ --selected-anchor runs/vrc_m0_dev/selected_anchor.json --fuel-audit runs/vrc_m0_dev/fuel_audit.json --m0-...`，输出：
  - M0 audit 状态（wiring/schema/fuel/exposure/观察间隔）；
  - selected anchor + 4 候选 pooled/分布；
  - VRC vs anchor（主 H1 三条件 + 二级门禁 + 安全门禁，dev mode 8/8）；
  - VRC vs NoCollab（第二主 H1 三条件）；
  - 每个门禁 PASS / FAIL / INVALID；
  - Overall 状态：`PASS`（全部可计算门禁通过）或 `FAIL` 或 `INVALID`；另附彩排级裁定 `rehearsal_verdict`：`READY_FOR_FINAL`（M0 pass ∧ 无 INVALID ∧ dev 主 H1 中位相对改善 > 0 ∧ dev NoCollab mean(VRC−NoCollab) < 0）否则 `DEV_BLOCKED`（列出原因）。
- [ ] **Step 2: 运行**：`python -m algorithms.evaluation.preregistration_vrc dev-rehearsal --seeds 66501..66508 ... --output-dir runs/vrc_m0_dev/`（生成 .json 与 .md）。
- [ ] **Step 3: 人工核对**：报告中不得把 dev 结果称为最终成功；若 INVALID → 停在 M0 并报告。
- [ ] **Step 4: Commit**：`git add algorithms/evaluation/runs/vrc_m0_dev/dev_rehearsal_report.* && git commit -m "docs(eval): dev-set rehearsal report (66501-66508)"`

## Task H: 预最终 manifest 生成与校验

**Files:**
- Output: `algorithms/evaluation/preregistration_vrc_manifest.json`
- 校验：`preregistration_vrc.py validate-manifest --manifest ...`

- [ ] **Step 1: 写失败测试**：manifest 结构/必填键/状态值（`READY_FOR_FINAL` 或 `DEV_BLOCKED`）/hash 校验失败传播。
- [ ] **Step 2: 实现 build-manifest**：内容至少含（spec §5 + 请求 Task H）：
  `repository_commit`、`repository_dirty=false`、`final.pt` hash、`selected_anchor` + 4 候选 checkpoint/config hash、network/route/session generator hash（`data/maps/...TotalMap_20.signals.net.xml`、`routes.rou.xml`、`simulation/sumo/session.py` 只读 hash）、`SUMO version`、`metric collector hash`、`gate_stats.py hash`、`preregistration_vrc.py hash`、`V2X config hash`（复用 `vrc_integration_audit.v2x_config_hash`，representative seed 1_066_501）、`NoCollab hook/version`（evaluate `vrc_mode=nocollab` 实现 commit）、`technical spec hash`、bootstrap 参数（b=100000/seed 20260806）、dev/final seeds、M0 审计结果、dev rehearsal 输出 hash、ai_frame 实际值、fuel 审计、exposure/schema availability、全部运行命令；最终评估输出 hash = `pending`。
- [ ] **Step 3: 状态裁定**：按 Task G `rehearsal_verdict` 写 `READY_FOR_FINAL` 或 `DEV_BLOCKED`；`DEV_BLOCKED` 时必须列出阻塞原因。
- [ ] **Step 4: validate-manifest**：重算全部 hash 对比，任一不一致 → exit 非零 + 明确字段；确保任何冻结工件（final.pt/spec/presets/session/collector/gate_stats/preregistration_vrc/V2X config）变化都会失败。
- [ ] **Step 5: Commit**：`git add algorithms/evaluation/preregistration_vrc_manifest.json && git commit -m "feat(eval): preregistration manifest READY_FOR_FINAL (or DEV_BLOCKED)"`

## 4. 全局验证（每 Task 后 + 最终）

```bash
cd /home/kemove/devdata1/gsb/citypulse-v2x-sim
/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python -m pytest algorithms -q
git diff --check
git status --short
git grep -nE '7750(1|2|3|4|5|6|7|8|9|10)' -- \
  ':!docs/superpowers/specs/2026-08-06-vrc-preregistration-design.md' \
  ':!docs/superpowers/plans/*'
```

最终 grep 只允许 specs/plans 命中（文档提及），任何运行结果/缓存/日志/命令命中最终种子 = 立即停止并修正。

## 5. 最终回报格式（完成后只给证据）

1. 分支 + commit 列表；2. 修改/新增文件清单；3. 测试命令与精确通过数；4. M0 各项 PASS/FAIL/INVALID 表；5. 统一 schema 覆盖方法；6. fuel 四查结果；7. selected anchor + 开发集数据；8. VRC Full vs anchor 彩排；9. VRC Full vs NoCollab 彩排；10. 二级/安全门禁状态；11. manifest 路径与 hash；12. final.pt hash 未变；13. 最终种子未运行证据；14. 尚存阻塞项；15. 下一步唯一允许动作。

## 6. 明确不做（超出本轮范围）

- 不跑 `77501–77510`；不重新训练；不修改 final.pt / 方案 3 控制结构 / 阈值 / 种子 / bootstrap 参数。
- 不实现严重冲突（TTC/DRAC）指标。
- 不修改 `simulation/`、`backend/` 任何代码（只读 hash/provenance）。
- 若任一 P0 问题在 Task 0/A 审计中被证伪（例如某方法无法在 algorithms/ 内接通末帧），立即停止并按 spec §0 记录“版本化例外”后报告，不自行扩大范围。
