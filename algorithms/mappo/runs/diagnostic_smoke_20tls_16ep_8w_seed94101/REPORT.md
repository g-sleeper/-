# MAPPO diagnostic smoke: 20 TLS, 8+8 workers, 2 generations

## Scope

This run validates diagnostic logging and 8+8 synchronous sampling. A paired
held-out full-network evaluation was subsequently added, but the checkpoints
still have only two policy updates. It is not an ep32 continuation or sufficient
evidence for a final algorithm ranking.

- Worktree: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo`
- Branch: `codex/mappo-v1`
- Local control: `critic_scope=local`
- MAPPO candidate: `critic_scope=global`
- Initialization: random, paired Actor seed 42 and Critic seed 43
- Training seeds: 94101-94116 for both methods
- Intersections: 20
- Workers: 8 per method, 16 SUMO workers concurrently
- CPU isolation: local 0-15, global 16-31
- Episode duration: 120 s
- Episodes/generations: 16 episodes, 2 generations per method

No Actor, Critic architecture, reward, state, action mask, PPO hyperparameter,
SUMO asset, demand, or evaluation metric was changed. The code change only adds
training diagnostics.

## Added diagnostics

- `explained_variance_pre`: return EV on the fresh rollout before the update.
- `explained_variance_post`: EV on the same batch after the update. The legacy
  `explained_variance` key remains an alias for this value.
- pre/post EV averaged across separately evaluated owner agents.
- maximum difference between recomputed pre-update values and rollout-stored
  values, detecting stale or mixed-policy batches.
- unique joint state count, unique `(joint state, agent mask, owner)` Critic
  input count, and joint-state reuse factor.
- valid action count, action fractions, and a short-window proxy measuring
  actions that were valid for an owner but never selected.

## Result

| Scope | Batch | EV pre | EV post | EV gain | Agent EV pre | Agent EV post | Joint states | Critic inputs | Arrived |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 1 | 0.386841 | 0.757236 | 0.370395 | -3.628226 | -0.894892 | 64 | 1280 | 6.2 |
| Local | 2 | 0.794532 | 0.927436 | 0.132904 | -5.426422 | -2.582230 | 64 | 1280 | 6.5 |
| Global | 1 | 0.147084 | 0.778237 | 0.631153 | -4.347367 | -0.474198 | 64 | 1280 | 6.2 |
| Global | 2 | 0.800700 | 0.934874 | 0.134175 | -1.626564 | -0.450200 | 64 | 1280 | 6.6 |

Both methods completed two full batches of 1280 transitions. Policy generation
advanced 0 to 2, `dropped_pending=0`, and no worker failed. Recomputed rollout
value error remained below `2.6e-7`, supporting same-policy-generation integrity.

Each batch contained 64 distinct joint states: 8 workers times 8 decisions in a
120-second episode. Each state was reused for 20 owners, while owner conditioning
created 1280 distinct effective Critic inputs. This confirms both the limited
global-context diversity and the absence of the feared unconditioned scalar
`V(s)` implementation.

Batch 2 pre-update EV is the first direct next-rollout generalization signal from
the previous update. It was about 0.80 for both methods, so the high post-update
EV is not solely same-batch memorization in this smoke.

The pooled EV and mean per-agent EV tell different stories. Pooled post-EV reached
0.93, while per-agent post-EV remained negative. This suggests pooled EV is
strongly helped by between-intersection return/value differences and can hide
poor within-intersection baseline quality. Global per-agent EV was less negative
than local in both batches, but neither is yet a healthy per-agent predictor.
This is a diagnostic result, not a causal conclusion about Actor performance.

Initial action fractions were identical for both methods:
`(0.450000, 0.367969, 0.122656, 0.059375)`. Batch 2 differed slightly after one
update. All actions that were valid for an owner were selected at least once in
this short window; that proxy does not prove the absence of long-horizon phase
starvation.

## Operational validation

- Local wall time: 134.8 s; Global wall time: 149.1 s, run concurrently.
- Final and episode-16 periodic checkpoints are byte-identical per method.
- Metadata records episode 16, generation 2, seeds 94101-94116, 8 workers, and
  120-second duration; Actor and Critic optimizer states are non-empty.
- File SHA-256: local
  `91cedcde8b8aadd0d9fca3dc1b8e83ec39004253db98f24a35cd73e37fa3e6c9`,
  global
  `cc66deb85543350d6b9f185cdc461140282a4cb136b10d0435a5d29a3e4f1246`.
- Known TLS 891 missing-green and emergency-braking warnings recurred. No
  junction collision was logged. No SUMO or upstream asset was changed.
- No residual SUMO or training process remained.

## Paired held-out full-network evaluation

Both episode-16 checkpoints were evaluated deterministically on all 20
intersections for 300 seconds during `off_peak`, using paired seeds 64201-64208
and eight workers. The Local and Global evaluations ran sequentially so that
host contention could not bias decision latency. These evaluation seeds do not
overlap the shared training range 94101-94116.

All 8/8 runs completed for each method, no run failed, and none of the six
official metrics was missing. Deltas below are `Global MAPPO - Local control`;
the confidence intervals are paired 10,000-sample bootstrap 95% intervals.

| Official metric | Local mean | Global mean | Paired delta (95% CI) | Reading |
|---|---:|---:|---:|---|
| Travel time (s, lower better) | 101.175 | 97.813 | -3.363 [-4.226, -2.392] | Global appears better among completed trips |
| Waiting time (s, lower better) | 6.635 | 10.189 | +3.554 [2.640, 4.411] | Global worse |
| Queue length (veh, lower better) | 0.0975 | 0.1063 | +0.0088 [0.0037, 0.0138] | Global worse |
| Throughput (veh/h, higher better) | 934.5 | 822.0 | -112.5 [-126.0, -96.0] | Global worse |
| Decision latency (ms, lower better) | 8.380 | 8.166 | -0.214 [-0.483, 0.038] | No clear difference |
| Fuel intensity (L/100 km, lower better) | 13.873 | 13.949 | +0.076 [0.039, 0.111] | Global worse |

The travel-time improvement is not enough to call this checkpoint better.
Global completed only 68.5 trips on average versus Local's 77.875, and its
completion rate fell from 9.308% to 8.184% (paired delta -1.124 percentage
points, 95% CI [-1.254, -0.956]). Consequently, the completed-trip travel-time
metric is conditioned on a smaller, easier subset of vehicles.

Metrics covering completed and unfinished traffic confirm degradation rather
than improvement: Global added 607.6 seconds of total waiting per seed (95% CI
[308.6, 893.2]), 887.7 seconds of total time loss (95% CI [552.4, 1206.1]),
and 452.1 hard-braking events (95% CI [386.0, 521.3]). The smoke therefore
passes the execution-chain gate but fails the performance gate: after only two
updates, this Global/MAPPO policy does not surpass its paired Local control.

Evaluation artifacts:

- `evaluation/local_seed64201_64208.json`
- `evaluation/global_seed64201_64208.json`
- `evaluation/paired_local_vs_global_seed64201_64208.json`

Known TLS 891 and emergency-braking warnings recurred. No worker failure or
missing official metric occurred, and no evaluator or SUMO process belonging to
this MAPPO run remained after completion. A separate CosLight evaluation using
seeds 9601-9604 started later under `/citypulse-v2x-sim`; it was not touched.

## Interpretation and next gate

8+8 workers are operationally safe on the currently idle 32-core server for
short paired runs. Increasing workers changes batch size and policy-update
cadence, so a future 4-vs-8 worker algorithm experiment must match total
environment transitions rather than compare generation numbers directly.

Before any ep64/full training:

1. evaluate existing ep20/24/28 local/global checkpoints on the same development
   seeds to locate traffic-policy degradation;
2. treat pooled EV as insufficient and retain per-agent/pre/next-rollout EV;
3. add a same-rollout frozen-Actor local/global advantage and gradient-direction
   probe if the checkpoint curve does not explain the degradation;
4. only then decide whether topology-conditioned or residual Critic ablations are
   warranted.
