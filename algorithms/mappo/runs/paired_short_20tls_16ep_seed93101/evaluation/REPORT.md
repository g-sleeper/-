# MAPPO-v1 20-TLS paired held-out evaluation

Date: 2026-08-01  
Worktree: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo`  
Branch: `codex/mappo-v1`

## Evaluation contract

- Compared the paired random-initialized episode-16 checkpoints produced from the same Actor seed 42, Critic seed 43, training seeds 93101–93116, 4 workers, 300 s episodes and four policy generations.
- Checkpoint metadata is identical except for `critic_scope=local|global`.
- Evaluation used deterministic Actor argmax on held-out seeds 63101–63108, which do not overlap the checkpoint training range.
- Both methods used demo_1–demo_20, off-peak demand, 300 s episodes, 15 s action intervals and eight parallel seed workers. The two methods ran sequentially so their decision-latency measurements did not compete for CPU.
- `model` mode builds local IPPO-v8 observations/candidate features only. It does not construct centralized state, call the Critic, accumulate rewards or create rollouts.
- All 16 evaluation sessions completed. All six official metrics were available; no missing value was imputed as zero.

## Official paired result

Delta is `MAPPO-v1 global - IPPO-compatible local`. Lower is better except throughput.

| Official metric | Local mean | MAPPO mean | Paired delta | Bootstrap 95% CI | Short-run reading |
|---|---:|---:|---:|---:|---|
| Average travel time (s) | 101.6963 | 100.1088 | -1.5875 | [-2.1537, -0.8150] | Nominally lower, but completion selection matters |
| Average waiting time (s) | 9.1875 | 11.5113 | +2.3238 | [+2.2675, +2.3875] | Worse |
| Average queue length (veh) | 0.0988 | 0.1013 | +0.0025 | [0.0000, +0.0063] | No clear improvement |
| Throughput (veh/h) | 912.0 | 837.0 | -75.0 | [-81.0, -67.5] | Worse |
| Decision latency (ms) | 8.2426 | 8.2420 | -0.0006 | [-0.1193, +0.1021] | Equivalent, as expected for identical Actor architecture |
| Fuel intensity (L/100 km) | 13.9350 | 13.9588 | +0.0238 | [+0.0125, +0.0325] | Slightly worse |

## Diagnostic paired result

- MAPPO completed 6.25 fewer vehicles per 300 s episode on average, 95% CI [-6.75, -5.625].
- Completion rate changed by -0.7467 percentage points, 95% CI [-0.8065, -0.6720].
- Total waiting over completed and unfinished trips increased by 353.93 s, 95% CI [+300.00, +410.58].
- Total time loss increased by 409.22 s, 95% CI [+357.09, +463.05].

The lower completed-trip travel-time mean must therefore not be read alone: MAPPO completed fewer trips and left more vehicles unfinished. Under this short checkpoint, the centralized Critic fitted returns better during training but did not yet produce a better traffic policy.

## Conclusion and gate

This experiment does **not** show MAPPO-v1 beating the paired local-Critic baseline after four PPO updates. It does show that the CTDE/evaluation chain is healthy: pure decentralized inference works, all workers and metrics completed, pairing metadata and held-out seeds were validated, and decision latency stayed unchanged.

Do not start full training from this result alone. The next useful gate is a paired medium continuation of both scratch-origin checkpoints with the same worker count, episode duration, new non-overlapping training seeds and equal policy-generation budget, followed by the same sealed evaluation seeds. New checkpoints now record and validate training worker count and episode duration; these two fields are N/A in the legacy episode-16 files and are instead evidenced by their immutable logs/report.

## Artifacts

- Local evaluation: `evaluation/local_seed63101_63108.json`
- MAPPO evaluation: `evaluation/global_seed63101_63108.json`
- Paired aggregation: `evaluation/paired_seed63101_63108.json`
