# Cooperative IPPO vs MAPPO paired-short experiment plan

> Execution workflow: Superpowers `executing-plans`  
> Remote worktree: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo`  
> Branch: `codex/mappo-v1`  
> Scope: bounded paired short training and held-out evaluation only; no long training

## 1. Causal comparison

Freeze every setting except the Critic information source:

| Field | Baseline | Candidate |
|---|---|---|
| Algorithm label | `cooperative_ippo` | `cooperative_mappo` |
| Model version | `cooperative_joint_v1` | `cooperative_joint_v1` |
| Reward scope | `shared_team` | `shared_team` |
| Critic scope | `local` | `global` |
| Critic target | `team_return` | `team_return` |
| Actor / local observation | unchanged IPPO-v8 | unchanged IPPO-v8 |
| Team reward | mean raw v5a, then one clip | identical |
| Joint rollout / GAE / PPO | frozen | frozen |
| Actor / Critic init seed | 42 / 43 | 42 / 43 |

The two team Critics must remain parameter-isomorphic, and initial Actor tensors must be exactly equal. Historical local-reward IPPO/CC-IPPO is not part of this causal comparison.

## 2. Frozen data budget

- Intersections: 20 (`demo_1..demo_20`)
- Training: 32 episodes per arm, 8 workers, 300 s, `off_peak`
- Training seeds: `95501..95532`, identical between arms
- Synchronous updates: four batches of eight episodes
- Held-out deterministic evaluation: seeds `65501..65508`, 8 workers, 300 s, identical between arms
- Evaluation seeds are disjoint from all new training and smoke seeds
- Checkpoint after every complete eight-episode batch

Because the server has 32 logical CPUs and unrelated workloads consume substantial CPU/GPU capacity, do not run both 8-worker arms concurrently. Alternate them by policy generation to reduce time-varying load bias:

1. cooperative IPPO ep08, then cooperative MAPPO ep08;
2. cooperative IPPO ep16, then cooperative MAPPO ep16;
3. cooperative IPPO ep24, then cooperative MAPPO ep24;
4. cooperative IPPO ep32, then cooperative MAPPO ep32.

Do not start a batch while an unrelated SUMO process is active. Wall-clock throughput is diagnostic only and not an effectiveness metric.

## 3. Preflight gate

- Confirm branch/HEAD and no staged changes.
- Confirm output directory does not already exist; never overwrite an earlier experiment.
- Run Actor-initialization equality, team-Critic parameter-isomorphism, algorithm-label, and seed-disjoint assertions.
- Confirm no active SUMO process.

## 4. Per-batch acceptance gate

For each arm and generation:

- all 8 expected workers complete exactly once;
- training seed range and period match the frozen schedule;
- `sampled_policy_generation = generation - 1` and saved generation increments exactly once;
- 64 complete joint windows, zero partial joint groups, zero shared-team dropped pending actions;
- `joint_reuse = 20` after Actor broadcast;
- global Critic has 64 owner-independent inputs; local Critic uses owner-local inputs;
- losses, gradients, returns, values, KL and entropy are finite;
- checkpoint metadata records the complete objective, seeds, 8 workers and 300 s;
- resume restores model, both optimizers and RNG before the next batch.

Any failed worker or invariant invalidates that entire arm batch. Stop the pair at the same completed generation; do not compare unequal training budgets.

## 5. Evaluation and paired report

Only after both ep32 checkpoints pass recovery:

1. Evaluate `cooperative_ippo` on seeds `65501..65508`.
2. Evaluate `cooperative_mappo` on the same seeds.
3. Run `algorithms.mappo.evaluate_paired` with IPPO as baseline and MAPPO as candidate.
4. Report per-seed paired differences, mean, median, standard deviation and bootstrap 95% CI for every available formal metric.
5. Preserve missing data as `N/A`; never substitute zero.
6. Report training diagnostics separately from held-out traffic metrics. Negative/positive Critic EV alone is not evidence of traffic improvement.

## 6. Hard stop

Write the commands, checkpoint SHA-256 values, per-generation training diagnostics, held-out evaluation results, paired summaries, missing-data fields, upstream SUMO warnings and resource-overlap notes into a new report under:

`algorithms/mappo/runs/cooperative_mappo_v1/paired_short_20tls_32ep_8w_seed95501/`

Then stop and report to the user. Do not extend training, tune hyperparameters/reward/Actor/state, select a best checkpoint, or start a long run without new approval.
