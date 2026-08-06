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
