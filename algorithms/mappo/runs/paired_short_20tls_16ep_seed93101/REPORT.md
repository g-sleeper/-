# MAPPO-v1 20-TLS paired short-training report

Date: 2026-08-01  
Worktree: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo`  
Branch: `codex/mappo-v1`

## Experiment contract

The causal variable was Critic information scope only.

| Setting | Local control | MAPPO-v1 |
|---|---|---|
| Critic scope | `local` | `global` |
| Initialization | random | random |
| Actor init seed | 42 | 42 |
| Critic init seed | 43 | 43 |
| Training seeds | 93101–93116 | 93101–93116 |
| Intersections | demo_1–demo_20 | demo_1–demo_20 |
| Period / duration | off_peak / 300 s | off_peak / 300 s |
| Episodes / workers | 16 / 4 | 16 / 4 |
| Update batches | 4 | 4 |
| Transitions per batch | 1600 | 1600 |

Before training, the complete Actor state dictionaries were verified bitwise identical. PPO configuration, local observation, candidate-phase semantics, action mask, reward, execution alignment, worker synchronization and evaluation definitions were unchanged.

## Result

| Batch | Local EV | Global EV | EV delta | Local critic loss | Global critic loss | Local arrived | Global arrived |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.662203 | 0.716094 | +0.053891 | 0.015901 | 0.013730 | 60.5 | 60.5 |
| 2 | 0.817517 | 0.909446 | +0.091929 | 0.009449 | 0.006634 | 63.8 | 64.2 |
| 3 | 0.891900 | 0.955234 | +0.063334 | 0.011273 | 0.006264 | 63.8 | 63.2 |
| 4 | 0.941152 | 0.979336 | +0.038184 | 0.008898 | 0.004217 | 62.8 | 63.5 |

Mean explained variance was 0.828193 for the local Critic and 0.890027 for the global Critic. Global was higher in all four update batches. Both runs completed 6400 transitions, four exact policy generations and zero dropped pending transitions.

This supports the narrower statement that centralized information improved value fitting in the first controlled short run. It does **not** show that MAPPO beats IPPO on traffic performance. The training-run arrived field is not the official paired evaluation and its difference was small and inconsistent by batch.

## Checkpoints

- Local: `local/ippo_v8_scratch_ep16.pt`
  - policy digest: `7e26ad71894970c4c2aed63efa642de4689b55c4489659c11279c1ef262a8b19`
  - file SHA-256: `3a52cc0021ae205953a66857fb52b82a2fa026e1d974d86123c6d720de53cf79`
- Global: `global/mappo_v1_scratch_ep16.pt`
  - policy digest: `5e786954dec705a9f7b0f2db5b55bef7fa559e84eeabe7c8667de3276a4b8ed6`
  - file SHA-256: `80c0d9de87ecdd2da50227e91da44371f6885f6990cf106dd3aa85b746c7e39d`

Both checkpoints restore episode 16, generation 4, training seeds 93101–93116, full model/optimizer/RNG state and schema/config metadata. Four periodic checkpoints exist for each run at episodes 4, 8, 12 and 16.

## Held-out gate result

The deterministic official evaluation is complete on seeds 63101–63108. All 16 sessions and all six metrics completed. The MAPPO checkpoint did not beat the local-Critic checkpoint after four updates: throughput fell by 75 veh/h and waiting rose by 2.3238 s on paired means. See `evaluation/REPORT.md`. No 32/200-episode extension was started.
