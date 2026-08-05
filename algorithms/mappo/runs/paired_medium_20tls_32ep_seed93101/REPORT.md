# MAPPO-v1 20-TLS paired medium continuation report

Date: 2026-08-01  
Worktree: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo`  
Branch: `codex/mappo-v1`

## Contract

The two scratch-origin ep16 checkpoints were resumed with the same continuation budget. Local and global training ran concurrently on disjoint CPU sets, while each method retained four SUMO-only collectors and one central learner.

| Setting | Local control | MAPPO-v1 |
|---|---|---|
| Resume checkpoint | local ep16 | global ep16 |
| Added episodes | 16 | 16 |
| Final episode / generation | 32 / 8 | 32 / 8 |
| New seeds | 93117–93132 | 93117–93132 |
| Full recorded seed range | 93101–93132 | 93101–93132 |
| Period / duration | off_peak / 300 s | off_peak / 300 s |
| Workers / intersections | 4 / 20 | 4 / 20 |
| Actor / Critic init seed | 42 / 43 | 42 / 43 |

Checkpoint metadata is identical except for `critic_scope`. New final checkpoints record `training_workers=4` and `episode_duration_s=300`.

## Continuation training health

| Batch | Seeds | Local EV | Global EV | Global - Local | Local arrived | Global arrived |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 93117–93120 | 0.955526 | 0.980767 | +0.025241 | 64.2 | 66.2 |
| 2 | 93121–93124 | 0.963947 | 0.983810 | +0.019863 | 66.2 | 67.0 |
| 3 | 93125–93128 | 0.981268 | 0.991252 | +0.009984 | 64.8 | 64.8 |
| 4 | 93129–93132 | 0.984460 | 0.987023 | +0.002563 | 65.8 | 65.8 |

Every batch contained 1600 transitions, advanced exactly one generation and had `dropped_pending=0`. Mean continuation EV was 0.971300 local versus 0.985713 global. Critic fit remained better for MAPPO, although the gap narrowed.

## Deterministic held-out development evaluation

Both ep32 checkpoints were evaluated sequentially on the same development seeds 63101–63108. Eight seeds ran in parallel inside each method. All 16 sessions completed and all six official metrics were available.

Delta is `MAPPO ep32 - local ep32`. Lower is better except throughput.

| Official metric | Local ep32 | MAPPO ep32 | Paired delta | Bootstrap 95% CI | Reading |
|---|---:|---:|---:|---:|---|
| Average travel time (s) | 98.6575 | 98.0975 | -0.5600 | [-0.7475, -0.3700] | Nominally lower; completion selection remains |
| Average waiting time (s) | 10.6188 | 11.9500 | +1.3313 | [+1.1613, +1.4813] | MAPPO worse |
| Average queue length (veh) | 0.1013 | 0.1013 | 0.0000 | [-0.0037, +0.0037] | Equivalent |
| Throughput (veh/h) | 840.0 | 817.5 | -22.5 | [-24.0, -19.5] | MAPPO worse |
| Decision latency (ms) | 8.1689 | 8.1325 | -0.0364 | [-0.2779, +0.2341] | Equivalent |
| Fuel intensity (L/100 km) | 13.9963 | 13.9488 | -0.0475 | [-0.0625, -0.0313] | MAPPO slightly better |

MAPPO completed 1.875 fewer vehicles per episode, 95% CI [-2.0, -1.625], and reduced completion rate by 0.224 percentage points. All-trip waiting and time-loss deltas had confidence intervals crossing zero, so they do not establish a difference at this sample size.

## ep16 to ep32 stage change

The relative gap narrowed, but neither method improved on the primary throughput/waiting signals.

| Stage delta (`ep32 - ep16`) | Local | MAPPO |
|---|---:|---:|
| Throughput (veh/h) | -72.0 | -19.5 |
| Average waiting (s) | +1.4313 | +0.4388 |
| Arrived vehicles | -6.0 | -1.625 |
| Completion rate | -0.7168 pp | -0.1941 pp |
| All-trip waiting (s) | +342.27 | +47.60 (CI crosses 0) |
| All-trip time loss (s) | +475.85 | +87.75 (CI crosses 0) |

Completed-trip travel time fell for both methods while fewer vehicles completed, so it must not be interpreted without throughput/completion diagnostics. Local degraded substantially more; MAPPO closed part of the relative gap primarily by degrading more slowly, not by improving absolute throughput or waiting.

## Checkpoints

- Local policy digest: `3cde18419a2d3800fe2e3feb2c449a7c66d67ad55de59efbc2e4c4c9bc672ab1`
- MAPPO policy digest: `5c5ffa048225f210f1eaba3e73072288623d105794ff5cf8cdd6c7a2e747218d`
- Local file SHA-256: `73d693a721f615f127f096e2532f39469e9e593d71a301fb3cae34aa4cb26697`
- MAPPO file SHA-256: `7376201fa85916dd15e02984c21c891852662afa2bab5c303373481ace41ae6a`

Each method has periodic checkpoints at episodes 20, 24, 28 and 32. The final file is byte-identical to its episode-32 periodic checkpoint. Both Actor and Critic optimizer states are non-empty.

## Conclusion

MAPPO-v1 still cannot be claimed to beat the paired local-Critic baseline at ep32. Centralized information consistently improves Critic fitting and the traffic-performance gap narrowed, but MAPPO still has lower throughput and higher waiting. Continuing blindly to ep64/full training is not justified because both policies moved away from their ep16 throughput/waiting results.

Before more training, the useful next diagnostic is checkpoint-curve evaluation of ep20/24/28 on the existing development seeds, plus reward/entropy/action-distribution analysis. This can determine whether performance peaked between updates, whether entropy collapse is contributing, and whether the frozen reward is weakly aligned with the official metrics. No SUMO or reward change should be made during that diagnosis.

## Artifacts

- `local/train_ep17_32.log`
- `global/train_ep17_32.log`
- `evaluation/local_seed63101_63108.json`
- `evaluation/global_seed63101_63108.json`
- `evaluation/paired_seed63101_63108.json`
