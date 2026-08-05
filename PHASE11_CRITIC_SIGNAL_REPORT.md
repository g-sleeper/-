# Phase 11 MAPPO-v1 critic-signal report

## Scope

This phase diagnoses the existing episode-32 Local-Critic control and Global-Critic MAPPO-v1 checkpoints without changing the Actor, observation, candidate semantics, reward, PPO hyperparameters, traffic assets, or training state. No learner update or long training was run.

The diagnostic implementation adds:

- per-intersection candidate availability, selection, and observed-green service accounting;
- v5a reward/raw-reward/component accounting with missing values represented as N/A;
- a frozen-Actor, same-rollout Local/Global Critic probe that recomputes values, GAE, normalized Actor score-function gradients, and Actor log-prob replay error;
- evaluation and training log integration that is read-only with respect to the policy update.

## Verification

- Focused diagnostic/protocol/evaluation tests: 19 passed.
- Full repository regression: 309 passed and 703 subtests passed.
- `python3 -m compileall -q algorithms/mappo`: passed.
- All four 20-TLS diagnostic batches completed with eight workers; each critic probe used 3,200 aligned transitions.
- Maximum replayed Actor log-probability error: `2.384185791015625e-7`.
- No MAPPO/SUMO process remained after the runs.

## Deterministic episode-32 action evaluation

Both checkpoints were evaluated on the same held-out seeds 63101-63108, 300 seconds, off-peak, eight workers, and decentralized deterministic Actor execution.

| Metric | Local Critic | Global Critic |
|---|---:|---:|
| Complete / failed runs | 8 / 0 | 8 / 0 |
| Arrived vehicles | 70.000 | 68.125 |
| Completion rate | 8.3632% | 8.1392% |
| Throughput (veh/h) | 840.0 | 817.5 |
| Average travel time (s) | 98.6575 | 98.0975 |
| Average waiting time (s) | 10.6188 | 11.9500 |
| Average queue (veh) | 0.10125 | 0.10125 |
| Fuel intensity (L/100 km) | 13.99625 | 13.94875 |
| Candidate phases observed | 52 | 52 |
| Never selected while available | 0 | 0 |
| Maximum observed service gap (s) | 90 | 75 |
| Minimum selection rate while available | 0.15 | 0.15 |

The Global Actor is not failing because an action mask permanently hides a candidate or because a candidate is never selected. It actually has the smaller maximum observed service gap. Its lower completed-trip travel time remains selection-affected because it completes fewer trips, while its throughput and waiting time are worse.

## Frozen-Actor, same-rollout Critic signal

The source Actor is held fixed, and the Local and Global Critic values are recomputed on exactly the same transitions before GAE. The Actor gradient is a diagnostic score-function surrogate with the same global advantage normalization used before PPO minibatching; it does not update parameters.

| Probe rollout source | Advantage correlation | Sign disagreement | Local adv std | Global adv std | Local grad norm | Global grad norm | Gradient cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Global Actor | 0.882314 | 24.9688% | 0.125243 | 0.094490 | 0.063456 | 0.065452 | 0.999302 |
| Local Actor | 0.881525 | 25.1875% | 0.124254 | 0.094604 | 0.064725 | 0.067615 | 0.999491 |

Some intersections differ sharply: on the Local-Actor rollout, agent 12 has advantage correlation -0.0895 and 55.625% sign disagreement, while agent 18 has 50% sign disagreement. Nevertheless, pooling all agents into the shared Actor update and globally normalizing advantages produces an almost identical aggregate gradient direction.

This is the main Phase 11 result: the centralized Critic changes many per-transition and per-agent advantage values, but under the current shared-Actor/global-normalization update it does not create a materially different aggregate Actor direction. Better return fitting alone therefore does not imply a better traffic policy.

## Reward accounting and metric alignment

On the Global-Actor rollout:

- mean reward and raw reward are both -0.005954; clipping fraction is 0;
- mean `D` is 0.022818 and mean `F_safe` is 0.038702;
- `B` is identically zero in this off-peak batch, so its correlations are N/A;
- mean `H` is -0.0000748 and its weighted contribution is negligible;
- across eight workers, reward mean correlates +0.7875 with arrived vehicles, -0.8274 with waiting, and -0.5776 with hard braking.

The reward direction is not inverted: higher reward generally accompanies more arrivals and less waiting. However, this off-peak diagnostic effectively leaves congestion `D` and safe flow `F_safe` as the dominant competing terms. Correlations from eight seeds are diagnostic, not causal estimates, and fuel correlations are throughput-confounded.

## Decision and next gate

Vanilla MAPPO-v1 has a healthy CTDE execution/training chain, but the episode-16-to-32 curve and Phase 11 signal probe do not justify ep64 or full training. The likely bottleneck is no longer an implementation failure, action starvation, or obviously inverted reward. It is the way heterogeneous per-agent Critic differences collapse into an almost unchanged shared Actor gradient.

The next safe step is a read-only per-agent Actor-gradient decomposition and normalization ablation simulator on saved rollouts. If a training experiment is approved after that, change exactly one factor and label it MAPPO-v2—for example per-agent advantage normalization—while retaining the vanilla MAPPO-v1 result as the baseline. Do not silently redefine vanilla MAPPO-v1.

Known upstream SUMO issues were only reported: TLS 891 missing-green warnings, emergency-braking warnings, and an occasional late junction collision. No SUMO asset was modified.
