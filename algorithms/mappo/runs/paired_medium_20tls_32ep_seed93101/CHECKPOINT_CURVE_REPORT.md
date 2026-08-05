# MAPPO-v1 checkpoint curve: ep16/20/24/28/32

## Scope and integrity

This is a read-only checkpoint diagnosis. No checkpoint was resumed, no model
was updated, and no SUMO asset or upstream controller was changed.

- Worktree: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo`
- Branch: `codex/mappo-v1`
- Checkpoints: Local and Global at episodes 16, 20, 24, 28 and 32
- Training origin: random initialization; Actor seed 42, Critic seed 43
- Training seeds: cumulative 93101-93132
- Evaluation seeds: 63101-63108; no overlap with training
- Evaluation: deterministic, 20 TLS, off-peak, 300 s, 15 s decisions
- Execution: eight seeds in parallel within a checkpoint; checkpoints run
  sequentially to avoid cross-checkpoint host contention

The newly evaluated ep20/24/28 checkpoints produced 48/48 complete sessions,
zero failed sessions, and zero missing official metrics. Together with the
existing ep16 and ep32 reports, the curve contains 80 complete sessions.

All three intermediate Local/Global checkpoint pairs have identical metadata
except `critic_scope`. Episode/generation is 20/5, 24/6 and 28/7. State and
reward schemas, Actor/Critic initialization seeds, PPO hyperparameters, workers,
duration, period and cumulative seed range match exactly within each pair.

## Official metric curve

Values are `Global MAPPO - Local control`; lower is better except throughput.

| Episode | Travel time (s) | Waiting (s) | Queue (veh) | Throughput (veh/h) | Latency (ms) | Fuel (L/100 km) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | -1.588 | +2.324 | +0.0025 | -75.0 | -0.001 | +0.0238 |
| 20 | +0.885 | +3.308 | +0.0050 | -19.5 | +1.187 | +0.0125 |
| 24 | +0.751 | +1.490 | 0.0000 | -34.5 | -1.189 | +0.0113 |
| 28 | -3.303 | -0.100 | -0.0038 | -36.0 | +0.947 | -0.0413 |
| 32 | -0.560 | +1.331 | 0.0000 | -22.5 | -0.036 | -0.0475 |

Throughput and completion are the stable discriminator:

| Episode | Local throughput | Global throughput | Local completion | Global completion |
|---:|---:|---:|---:|---:|
| 16 | 912.0 | 837.0 | 9.080% | 8.333% |
| 20 | 873.0 | 853.5 | 8.692% | 8.498% |
| 24 | 876.0 | 841.5 | 8.722% | 8.378% |
| 28 | 853.5 | 817.5 | 8.498% | 8.139% |
| 32 | 840.0 | 817.5 | 8.363% | 8.139% |

Global has lower throughput and completion at every checkpoint. Its best
absolute throughput is ep20, after which it falls from 853.5 to 817.5 veh/h.
The smallest paired throughput deficit is also ep20 (-19.5 veh/h, bootstrap
95% CI [-24.0, -15.0]); the deficit never crosses zero.

Completed-trip travel time changes sign across checkpoints and cannot override
that result. Whenever Global reports a lower travel time it also completes fewer
vehicles, so the completed subset is smaller and selection-affected. At ep28,
for example, travel time is 3.303 s lower but Global completes exactly three
fewer vehicles per seed and throughput remains 36 veh/h lower.

All-traffic waiting/time-loss diagnostics are worse for Global at ep16 and ep20,
mixed and statistically unclear at ep24/32, and slightly better at ep28 despite
lower completion. There is no checkpoint where Global simultaneously improves
throughput, completion and congestion.

Decision-latency deltas alternate sign even though deployed Actor architecture
and compute are identical and the Critic is not called in model mode. These
blockwise wall-clock differences are host noise, not evidence that centralized
training changes decentralized inference cost.

## Training diagnostics versus traffic

The EV values below are the legacy post-update, same-batch Critic EV. Entropy is
the PPO training entropy at that checkpoint. Actor distance is the relative L2
distance between the paired Local and Global Actor parameter vectors.

| Episode | Local EV | Global EV | Local entropy | Global entropy | Actor relative L2 |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.941152 | 0.979336 | 0.886249 | 0.881242 | 2.50% |
| 20 | 0.955526 | 0.980767 | 0.879574 | 0.865651 | 3.07% |
| 24 | 0.963947 | 0.983810 | 0.865012 | 0.835595 | 3.68% |
| 28 | 0.981268 | 0.991252 | 0.832770 | 0.797391 | 4.40% |
| 32 | 0.984460 | 0.987023 | 0.795143 | 0.754410 | 4.79% |

Global Critic EV is higher at every checkpoint, but no checkpoint wins on
throughput/completion. The Actor pair also moves monotonically apart while
Global entropy falls faster. Centralized information is therefore influencing
advantages and Actor gradients; the problem is not that IPPO was accidentally
turned into MAPPO or that both Actors stayed identical. The evidence instead
points to useful return fitting failing to translate into useful policy-update
directions, with faster policy concentration as a concrete suspect.

The Global rollout return-target mean is less negative than Local throughout
ep16-32 while its held-out throughput remains lower. This is additional evidence
for checking reward/advantage alignment, although rollout return means from
different trajectories are not a causal metric by themselves.

## SUMO observations

Known TLS 891 missing-green and emergency-braking warnings recurred. The same
junction-collision signature near 297.7 s appeared in Global ep20/24, in both
Local and Global ep28, and previously in Global ep32. This is not unique to the
centralized Critic. It is reported only; network, routes, tlLogic, demand and
upstream control remain untouched.

## Decision and next diagnostic gate

Do not start ep64/full training from this configuration. The checkpoint curve
does not show a hidden point at which vanilla MAPPO surpasses the paired Local
control; more updates after ep20 reduce Global absolute throughput.

Before changing the algorithm, add read-only diagnostics with tests:

1. per-TLS/per-candidate evaluation action counts, valid availability, selection
   rates and maximum service gaps, to test whether falling entropy corresponds
   to candidate-phase starvation;
2. a frozen-Actor, same-rollout Local-versus-Global advantage probe: per-agent
   correlation, sign disagreement, scale and Actor-gradient cosine similarity;
3. per-reward-term rollout accounting and correlation with throughput,
   completion and all-traffic waiting, to locate reward/evaluation mismatch.

Only after these probes should we decide between an advantage-normalization
change, a residual Local+Global Critic, or a topology-aware Critic ablation. Do
not change Actor, reward, state and PPO parameters together.

## Artifacts

- `checkpoint_curve/ep20/{local,global,paired}_seed63101_63108.json`
- `checkpoint_curve/ep24/{local,global,paired}_seed63101_63108.json`
- `checkpoint_curve/ep28/{local,global,paired}_seed63101_63108.json`
- existing ep16 and ep32 evaluation JSONs under their run `evaluation/` folders

