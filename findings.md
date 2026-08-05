# MAPPO-v1 findings

## Repository and runtime

- IPPO source worktree: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-ippo-next`.
- MAPPO worktree: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo`.
- MAPPO branch/base: `codex/mappo-v1` at `e5d6f7c`.
- Existing IPPO regression result: 84 tests passed.
- Published checkpoint SHA-256: `5656e351dc66aa7ffebd50d6a01109aff6a71bca393976eb45e9dca70c7ef107`.
- IPPO checkpoint has actor/critic/optimizers but lacks `policy_generation`.
- `origin/feature/rl` is stale relative to the verified IPPO worktree and must not be used as MAPPO base.
- `HANDOFF.md` is untracked in the source worktree and must be preserved manually.

## Frozen IPPO-v8 behavior

- Local observation dimension is `112 + number_of_controlled_intersections` (132 for 20 TLS, 116 for 4 TLS).
- Candidate action feature dimension is 11.
- Maximum candidate action dimension is 4.
- ETA buckets are `(0, 15]` and `(15, 30]` seconds.
- Decision interval is 15 seconds.
- PPO constants: actor LR 3e-4, critic LR 1e-4, gamma .99, GAE lambda .95, clip .2, entropy .01, 4 epochs, batch 128, grad clip .5, Huber delta 10.
- Current IPPO actor is a shared local observation encoder plus a shared candidate-phase scorer.
- Current critic is local-only and predicts one scalar value for each agent transition.

## Road network implications

- 20 heterogeneous intersections: phase counts from 1 to 4 and incoming lanes from 3 to 19.
- Explicit controlled-intersection adjacency is sparse; most intersections have no direct controlled neighbor in the manifest.
- Full global state is retained for MAPPO-v1 as specified, while topology/zone critics are deferred ablations.
- Known SUMO warning: demo_19 / TLS 891 missing green link index 7. Report only; do not modify SUMO assets.

## Evaluation and seeds

- Required metrics preserve N/A for missing data.
- Historical training seeds occupy roughly 87101-88492.
- Historical model-selection evaluation repeatedly used 62001-62004; those are not a sealed final test set.
- Proposed MAPPO development seeds: smoke 93001-93016; paired train 93101-93332; development evaluation 63101-63108; final evaluation reserved separately.

## MAPPO structural decision

- Actor inputs remain strictly local and should have no global-state parameter in its public forward/evaluate API.
- Central critic consumes `[batch, agents, obs_dim]`, a boolean agent mask, and owner agent index.
- Value is agent-conditioned because rewards and GAE remain local per intersection.
- A missing real intersection invalidates a rollout even though the tensor schema supports a mask.

## Exact IPPO network compatibility findings

- IPPO actor state keys are `actor_body.*` and `phase_actor.*`; the MAPPO actor uses the same names and layer order.
- IPPO initializes actor hidden layers orthogonally with gain `sqrt(2)` and the final phase scorer with gain `0.01`; MAPPO preserves these values.
- IPPO masks invalid action logits with the finite value `-1e8`; MAPPO preserves this exact constant.
- IPPO critic keys are intentionally not reused because the MAPPO centralized critic has a different value architecture.

## Protocol integration findings

- IPPO exposes only `initialize`, `step`, and `finish` from its package boundary; MAPPO should preserve this Protocol 2.0 surface.
- `StateBuilder` is a self-contained class and can be reused without importing IPPO's module-global trainer/session state.
- Current IPPO stores signal-execution commands separately from pending transitions. `_observe_signal_execution` clears a command when its requested target becomes green, but `_complete_pending` does not explicitly require that confirmation.
- MAPPO must therefore keep the same reward window while adding a hard trainability gate: a pending transition is committed only after its requested phase has been observed as the applied GREEN phase. A mismatch invalidates the worker rollout.
- `reason=completed` in the existing fixed-duration runner is treated as a time-limit completion and bootstraps an observed partial transition; `error` and `stopped` discard the entire rollout.
- IPPO v5a reward uses `REWARD_MIN=-3`, `REWARD_MAX=1`, occupancy spillback above 70%, normalized delay/stopped/queue congestion, safe crossing flow, and waiting gain. MAPPO will port this as a pure accumulator rather than depend on IPPO module globals.

## Implementation and smoke findings

- The isolated Git worktree does not automatically receive ignored generated SUMO manifests/network/signals. MAPPO now has a byte-identical runtime copy; this is an environment prerequisite rather than an algorithm or network change.
- A failed/incomplete first smoke proved the complete-batch guard: validation aborted before the optimizer and no checkpoint was saved.
- The successful four-worker smoke produced 128 aligned transitions and exactly one central update with no dropped pending transition.
- Negative explained variance (`-1.687105`) after one tiny random-initialization update is not evidence of a broken chain and is not a performance result. The paired 20-TLS short run must determine whether it improves with data and whether Actor advantages/traffic metrics respond.
- The known TLS 891 warning is emitted even in a demo_1–demo_4 controlled smoke because SUMO loads the full network tlLogic. It remains upstream and was not changed.
- Current failure handling is correctness-safe but waits for already-running process-pool workers after one worker fails. Fail-fast cross-process cancellation is an efficiency/operability improvement to make before any long run, not a blocker for the verified short smoke.

## First 20-TLS paired short-training result

| Batch | Local Critic EV | Global Critic EV | Global - Local | Local arrived | Global arrived |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.662203 | 0.716094 | +0.053891 | 60.5 | 60.5 |
| 2 | 0.817517 | 0.909446 | +0.091929 | 63.8 | 64.2 |
| 3 | 0.891900 | 0.955234 | +0.063334 | 63.8 | 63.2 |
| 4 | 0.941152 | 0.979336 | +0.038184 | 62.8 | 63.5 |

- The global Critic fit returns better in all four paired batches, with mean explained variance 0.890027 versus 0.828193. This is the first positive evidence that centralized information is useful under the frozen contract.
- The effect is not yet a traffic-performance result. Training-run `arrived` differs only marginally and changes direction by batch; it is not the official six-metric deterministic held-out evaluation.
- PPO diagnostics were numerically healthy in both groups: finite losses/gradients, non-zero Actor gradients, approximate KL near zero, clip fraction zero, and no pending transition drops.
- The identical first-batch sample count and arrived summary are a useful pairing sanity check, but exact trajectory identity was not logged and should not be overstated.
- Do not extend training based only on Critic EV. Next implement/verify MAPPO checkpoint deterministic evaluation through the unchanged official collector, then compare both checkpoints on disjoint seeds 63101–63108 with N/A preservation and paired confidence intervals.

## First 20-TLS paired held-out evaluation

- All eight local and eight MAPPO evaluation sessions completed on disjoint seeds 63101–63108. The official six metrics had no missing values.
- MAPPO-minus-local paired means and bootstrap 95% intervals were: travel time -1.5875 s [-2.1537, -0.8150], waiting +2.3238 s [+2.2675, +2.3875], queue +0.0025 veh [0, +0.0063], throughput -75 veh/h [-81, -67.5], latency -0.0006 ms [-0.1193, +0.1021], and fuel intensity +0.0238 L/100 km [+0.0125, +0.0325].
- Completed-trip travel time alone is misleading here. MAPPO completed 6.25 fewer vehicles per episode, left 6.25 more unfinished, reduced completion rate by 0.7467 percentage points, increased all-trip waiting by 353.93 s and increased all-trip time loss by 409.22 s.
- The current short result therefore says: centralized information improved Critic return fitting, pure CTDE inference retained the same latency, but four PPO updates were insufficient to outperform the local-Critic traffic policy.
- Pair validation confirmed all saved training metadata is identical except `critic_scope`. The legacy ep16 checkpoints did not yet store workers/duration; their immutable command logs and short-training report establish 4 workers and 300 s. Future checkpoints now store and resume-check both fields.
- The known TLS891 missing-green and emergency-braking warnings recurred. They were reported only; no SUMO or upstream asset was changed.

## ep32 medium continuation and evaluation

- Both policies resumed from scratch-origin ep16 checkpoints to episode 32/generation 8 using identical seeds 93117–93132. All new batches were complete, generation-pinned and execution-aligned with zero pending drops.
- Global Critic EV exceeded local in every continuation batch (mean 0.985713 versus 0.971300), but the EV gap shrank across batches. Centralized state remains useful for value fitting.
- At ep32, MAPPO still had lower throughput (-22.5 veh/h, 95% CI [-24, -19.5]) and higher waiting (+1.3313 s, 95% CI [+1.1613, +1.4813]). Fuel intensity was slightly better (-0.0475 L/100 km), while queue and latency were equivalent.
- MAPPO completed 1.875 fewer vehicles per evaluation episode. Its lower completed-trip travel time is again selection-affected and cannot outweigh the throughput/completion result.
- From ep16 to ep32, local throughput fell 72 veh/h and MAPPO fell 19.5 veh/h. Waiting rose 1.4313 s local and 0.4388 s MAPPO. The relative gap narrowed because MAPPO degraded less, not because it improved the main traffic metrics.
- Entropy continued downward in both runs and was lower for global by the final batch (0.754410 versus 0.795143). Combined with worsening held-out traffic metrics, this supports evaluating intermediate ep20/24/28 checkpoints before allocating more training.
- One global seed logged a junction collision at simulation time 297.7 s. The paired waiting/throughput direction was consistent across seeds, so the conclusion does not depend on that single event. Report only; do not alter SUMO.

## Critic diagnostic and 8+8-worker smoke

- The feared unconditioned `V(s)` bug is absent. With 8 workers and 120-second episodes, each batch contained 64 unique joint states but 1280 distinct `(joint state, mask, owner)` Critic inputs. The reuse factor is exactly 20.
- The previously reported EV is post-update EV on the same batch. Batch-2 pre-update EV, which measures the previous Critic on the next rollout, was 0.794532 local and 0.800700 global. Same-batch memorization is therefore not the whole explanation in this smoke.
- Pooled and per-agent EV diverge sharply. Local/global batch-2 pooled post-EV was 0.927436/0.934874, while mean per-agent post-EV was -2.582230/-0.450200. Between-intersection level differences can dominate pooled EV and hide poor within-intersection baselines.
- Global per-agent post-EV was less negative than local in both batches, but it remained below zero. Centralized context may improve value fitting without yet producing a sufficiently useful per-agent baseline.
- Initial action fractions were bitwise paired at the aggregate level; after one update the methods diverged only slightly. No valid candidate action was completely unselected during the short window, but this is not a long-horizon starvation guarantee.
- 8+8 workers are stable on the idle 32-core host with two CPU cores available per worker. Changing from 4 to 8 workers changes batch size and update cadence, so future performance comparisons must match environment transitions rather than generations alone.
- A paired held-out evaluation of these two-update checkpoints on full 20-TLS seeds 64201-64208 completed without failures or N/A metrics. Global MAPPO lost 112.5 veh/h throughput (95% CI [-126, -96]), 1.124 completion-rate percentage points, and added 3.554 s completed-trip waiting, 0.0088 veh queue and 0.076 L/100 km fuel intensity.
- Global's completed-trip travel time improved by 3.363 s, but it completed 9.375 fewer vehicles per episode and increased total waiting and time loss including unfinished traffic. This is selection bias, not evidence of superior network control.
- The diagnostic changes did not alter Actor/Critic math. The new evaluation measures the freshly trained checkpoint, not an expected behavioral effect of logging changes.

## ep16-32 checkpoint curve

- The five-node held-out curve contains 80 complete 20-TLS sessions with no failed run or missing official metric. ep20/24/28 metadata is exactly paired except for `critic_scope`.
- MAPPO throughput is below Local at all nodes: -75.0, -19.5, -34.5, -36.0 and -22.5 veh/h at ep16/20/24/28/32. Completion rate is also lower at all nodes. ep20 is the closest relative point and the best absolute MAPPO throughput point; further updates do not reverse the result.
- Completed-trip travel time changes sign and is selection-affected because MAPPO completes fewer vehicles at every checkpoint. It cannot be treated as a win when throughput/completion are lower.
- Global Critic post-update EV stays higher, yet Global Actor entropy falls faster: 0.8812→0.7544 versus Local 0.8862→0.7951. Paired Actor distance grows monotonically from 2.50% to 4.79%. The centralized Critic changes policy updates but does not supply a better traffic-improving direction.
- Global rollout return targets are less negative while held-out throughput remains lower. Combined with faster entropy loss, this motivates a same-rollout advantage/gradient-direction probe and reward-term alignment audit before any algorithm change.
- Decision-latency deltas alternate sign despite identical deployed Actor compute and no Critic inference. Treat these blockwise differences as host noise, not a CTDE deployment-cost effect.

## Phase 11 action, Critic-signal and reward diagnosis

- Deterministic episode-32 action accounting rules out candidate starvation as the MAPPO gap: all 52 candidates were available and selected across all eight seeds for both policies, and Global's maximum observed service gap was 75 s versus 90 s Local.
- Frozen-Actor probes are distribution-symmetric. On Global-Actor and Local-Actor rollouts, Local/Global advantage correlation was 0.8823/0.8815 and sign disagreement was 24.97%/25.19%, so the centralized Critic materially changes individual credit signals.
- After the same global advantage normalization used by the trainer, aggregate Actor-gradient cosine was 0.999302 on Global-Actor rollouts and 0.999491 on Local-Actor rollouts. Critic differences are largely cancelling when combined through the shared Actor.
- Per-agent signal differences remain large despite aggregate cancellation. For example, Local-Actor agent 12 had negative Local/Global advantage correlation and 55.625% sign disagreement; agent 18 had 50% sign disagreement.
- Global advantage standard deviation was about 0.0945 versus about 0.125 for Local on both rollout distributions. The centralized baseline compresses advantage scale while shifting more samples negative, but it does not materially rotate the pooled update direction.
- Reward accounting does not show a sign inversion. On Global-Actor rollouts, reward mean correlated +0.7875 with arrivals and -0.8274 with waiting. These eight-worker correlations are diagnostic and must not be treated as causal.
- The off-peak reward is structurally sparse: spillback term `B` was exactly zero, reward clipping never activated, and the weighted waiting-gain term was negligible. The effective signal was dominated by congestion `D` versus safe flow `F_safe`.
- The current evidence narrows the bottleneck to shared-policy credit aggregation/normalization rather than CTDE wiring, applied-action alignment, action masking, candidate starvation, or an obviously reversed reward.
- Vanilla MAPPO-v1 should remain frozen as the baseline. Any per-agent normalization or other update change must be a separately named one-factor MAPPO-v2 ablation and should first be simulated read-only on saved rollouts.

## Phase 12 per-agent Actor-gradient decomposition

- The direct gradient is exactly decomposable into intersection contributions; maximum reconstruction error across all modes is below `3.3e-8`. The Phase 11 current-gradient result therefore was not an aggregation implementation artifact.
- Current global normalization strongly weights `demo_11`: it contributes 46.05% of the summed Local contribution norms and 45.22% of Global. `demo_13` contributes zero Actor gradient because it has exactly one candidate action.
- Per-agent normalization successfully reduces `demo_11` dominance to 12.90%/14.35%, but Local/Global aggregate gradient cosine remains 0.998108 versus 0.999302 under the current trainer.
- Per-agent normalization rotates each method modestly relative to its current update (Local cosine 0.991928, Global 0.995110), but does not make the centralized Critic produce a meaningfully distinct net direction.
- Intersection-level disagreement becomes visible after balancing: `demo_10` Local/Global contribution cosine is -0.9312, `demo_3` is -0.4757 and `demo_2` is 0.0902.
- Magnitude-weighted coherence worsens from 0.7328/0.7103 under global normalization to 0.6051/0.5644 under per-agent normalization. Balancing removes dominance but increases cancellation among intersections.
- The per-agent-normalization MAPPO-v2 hypothesis is not strong enough for training. The next read-only question is whether Local/Global advantages have different covariance with action scores/candidate choices; Actor updates depend on that covariance, not on advantage prediction quality alone.

## Phase 13 action-conditioned Actor-score covariance

- All 52 observed candidate groups reconstruct the existing global-normalized Actor loss gradient with maximum absolute error `3.446e-8`; the conditional-mean plus covariance identity reconstructs with error `1.397e-9`.
- The within-action covariance component is substantial in magnitude (58.56%/61.39% of the Local/Global complete-gradient norm) and has Local/Global cosine 0.993145. The action-conditional mean component cosine is 0.991348.
- These component cosines are lower than the final complete-gradient cosine 0.999302. Their Local/Global differences partially cancel on recombination, so centralized credit differences do not survive shared-Actor aggregation strongly.
- Local and Global conditional-mean best candidates disagree at 7 of 19 multi-action intersections; 13 of 50 pairwise candidate contrasts reverse sign. The complete per-intersection gradient is opposite at demo_5/demo_6, and the covariance gradient is opposite at demo_2/demo_3/demo_10.
- `demo_11` continues to dominate with 46.05%/45.22% of summed Local/Global per-intersection weighted-gradient norms and 35.79%/33.80% of covariance norms. Disagreement at lower-magnitude intersections is overwhelmed in the shared update.
- Conditional action means are observational because action choice and availability depend on state; they are policy-gradient diagnostics, not causal phase-action values.
- The evidence supports the earlier hypothesis: the Global Critic contains useful differentiated credit, but vanilla shared-Actor aggregation is not turning it into a materially different batch policy update. A one-step cloned-Actor probability/KL response should be checked read-only before any one-factor MAPPO-v2 Actor-sharing ablation.

---

# 冻结结论（2026-08-05 归档定稿）

> 本节由 A+ 归档流程写入。MAPPO-v1 / v1.1-AS 已按预注册 hard stop 冻结为**研究负结果归档**；Phase 14 登记为条件触发后续研究，不解除 hard stop。

## 已证实

- owner-conditioned centralized critic 可以产生 agent/action-conditioned 信用差异（P13：动作均值与组内协方差分量余弦 0.991348 / 0.993145，7/19 多动作路口最优候选排序反转、13/50 候选对对比符号反转）；
- 这些差异经过共享 Actor 聚合后基本抵消（Local/Global 聚合梯度余弦 ≈ **0.999302**；P11 优势符号不一致约 24.97%，但 Actor 梯度几乎相同）；
- 简单 per-agent 梯度归一化不能恢复有效策略分离（P12：demo_11 贡献集中度 46.05%/45.22% → 12.90%/14.35%，但 Local/Global 余弦仅从 0.999302 → 0.998108，coherence 从 0.733/0.710 降至 0.605/0.564）；
- v1.1-AS 未通过多指标 hard stop（24 held-out seed 配对：旅行时间 -4.8946 s [95% CI -5.52, -4.31]、已完成等待改善，但吞吐无显著优势、平均队列/油耗/未完成车辆等待显著恶化；95911 组 end waiting 约 550–566 → 5441–6528，并记录一条 SUMO junction collision 警告）；
- 根因定位：**共享 Actor 的信用聚合抵消**，而非 centralized critic 信息缺失。

## 未证实

- Actor factorization 能否把 critic 的信用差异转化为不同策略响应（Phase 14 未运行）；
- Jacobian probe 是否能预测长期训练收益；
- MAPPO-v2 是否能超过 IPPO。

## 明确不应声称

- "中央 Critic 没学到信用差异"；
- "MAPPO 只需要更多训练"；
- "共享 Actor 本身一定不可行"；
- "Phase 14 一定会改善性能"。

## Phase 14 状态：Deferred / conditional gate

**归档 MAPPO-v1 ≠ 永久否定 MAPPO-v2。** 已结束的负结果与尚未验证的新假设严格分开。

Phase 14（read-only one-step policy response / Jacobian probe → 仅当出现可测量 owner/action policy-response 分离才设计 Actor-factor 配对实验）**不属于当前 MAPPO-v1 工作范围**。恢复条件需**同时满足**：

1. 项目主线确实需要重新投入 MAPPO；
2. GPU/CPU 资源空闲（当前 GPU 被 rfdetr / GNRED 无关任务占用）；
3. 明确批准解除 hard stop；
4. probe 有预注册判据（先写假设与通过门槛，再运行）；
5. probe 只读，不触发训练、不写 checkpoint；
6. 只有出现可测量的 owner/action policy-response 分离，才允许设计 Actor-factor 配对实验。
