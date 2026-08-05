# Cooperative MAPPO-v1 20-TLS Paired-Short Report

Date: 2026-08-04

## Decision

**Hard-stop cooperative MAPPO-v1 at episode 32. Do not add training volume.**

The global centralized Critic produced a small mean throughput gain, but its
95% paired bootstrap interval crossed zero. At the same time, waiting, total
waiting, queue length, travel time, hard braking, and fuel intensity became
significantly worse. The frozen criterion required a meaningful throughput or
waiting advantage by episode 32; that criterion was not met.

This is a short-run continuation decision, not a universal claim that MAPPO can
never work on this network.

## Compared algorithms

- `cooperative_ippo`: decentralized shared Actor, local Critic, shared team
  reward, team-return target.
- `cooperative_mappo`: the same decentralized shared Actor, global 20-TLS
  centralized Critic, shared team reward, team-return target.
- Both started randomly with Actor seed 42 and Critic seed 43.
- Only `algorithm_variant` and `critic_scope` differ in the paired checkpoint
  metadata. All other frozen training metadata is identical.

`cooperative_ippo` is the same-objective local-Critic control. It is not the
production IPPO v8 local-reward algorithm. This experiment isolates the value
of centralizing the Critic under a faithful cooperative objective; it does not
claim a final production IPPO-v8-versus-MAPPO ranking.

## Frozen protocol

| Item | Value |
|---|---|
| Network | 20 intersections, unchanged SUMO network/routes/tlLogic/demand |
| Period | `off_peak` |
| Training | 32 episodes per arm, 300 s/episode, 8 workers |
| Synchronous updates | Four complete 8-worker batches |
| Training seeds | 95501-95532, identical between arms |
| Evaluation | 8 workers, 300 s, deterministic Actor |
| Held-out seeds | 65501-65508, identical between arms |
| Model/objective | `cooperative_joint_v1`, `shared_team`, `team_return` |
| Actor | IPPO-v8 local observation, shared parameters, decentralized execution |
| Decision interval | 15 s |
| Bootstrap | 10,000 paired resamples, seed 20260804 |

Training and evaluation seed ranges are disjoint.

## Training-chain acceptance

Every accepted batch satisfied:

- 8/8 workers completed; no partial on-policy update was accepted.
- 160 synchronized joint windows and 3,200 Actor samples per batch.
- Exact sampled generation and one generation increment per accepted batch.
- `dropped_pending_count=0`; requested/applied action alignment was preserved.
- Global Critic: 160 global inputs per batch. Local Critic control: 3,200 local
  inputs per batch.
- Both arms finished at episode 32 and policy generation 4.
- Complete restore verification passed for policy, Actor/Critic optimizers,
  Python/NumPy/Torch CPU/CUDA RNG, episode, generation, schemas, seeds, and
  critical configuration.

Final checkpoint SHA-256:

- cooperative IPPO: `751e8298d365b017c017033ce579f871c696a695fd6e0f6b53130f0ace5f8ee7`
- cooperative MAPPO: `d18c93961d762c9601c1cc206adee911b9ab10ba1bfdb13f38ae531a4f73c383`

## Training diagnostics

| Arm | Ep | Critic inputs | Advantage abs | EV pre -> post | Actor grad | Critic grad |
|---|---:|---:|---:|---:|---:|---:|
| MAPPO/global | 8 | 160 | 0.0992 | -5.474 -> 0.517 | 0.0488 | 0.0357 |
| MAPPO/global | 16 | 160 | 0.0608 | 0.386 -> 0.532 | 0.0510 | 0.0283 |
| MAPPO/global | 24 | 160 | 0.0568 | 0.411 -> 0.494 | 0.0535 | 0.0290 |
| MAPPO/global | 32 | 160 | 0.0534 | 0.353 -> 0.473 | 0.0483 | 0.0298 |
| IPPO-control/local | 8 | 3,200 | 0.2743 | -0.634 -> 0.626 | 0.0539 | 0.1366 |
| IPPO-control/local | 16 | 3,200 | 0.0875 | 0.899 -> 0.949 | 0.0535 | 0.0524 |
| IPPO-control/local | 24 | 3,200 | 0.0770 | 0.941 -> 0.956 | 0.0596 | 0.0457 |
| IPPO-control/local | 32 | 3,200 | 0.0685 | 0.939 -> 0.953 | 0.0573 | 0.0398 |

The centralized Critic remained finite and learned a nontrivial value function,
but its final advantage magnitude and Actor gradient were smaller. Better or
finite value fitting alone did not translate into a better decentralized Actor.

## Held-out paired results

Deltas are `cooperative_mappo - cooperative_ippo`. Positive is good only for
arrivals/throughput/completion; positive is bad for waiting, queue, travel,
braking, and fuel.

| Metric | Local-Critic mean | Global-Critic mean | Paired delta | 95% bootstrap CI | Judgment |
|---|---:|---:|---:|---:|---|
| Arrived | 69.25 | 70.50 | +1.25 | [-0.125, 2.50] | inconclusive |
| Throughput (veh/h) | 831.0 | 846.0 | +15.0 | [-1.5, 30.0] | inconclusive |
| Completion rate | 0.08274 | 0.08423 | +0.00149 | [-0.00015, 0.00299] | inconclusive |
| Avg waiting (s) | 6.896 | 9.506 | +2.610 | [2.120, 3.125] | significantly worse |
| Total waiting (s) | 16070.5 | 16553.1 | +482.5 | [363.3, 629.8] | significantly worse |
| Avg queue (veh) | 0.1000 | 0.1063 | +0.00625 | [0.00250, 0.00875] | significantly worse |
| Avg travel time (s) | 94.979 | 97.445 | +2.466 | [0.545, 4.196] | significantly worse |
| Hard braking | 8213.9 | 8356.6 | +142.8 | [56.1, 214.3] | significantly worse |
| Fuel intensity (L/100 km) | 13.936 | 14.079 | +0.1425 | [0.1263, 0.1600] | significantly worse |

All eight evaluation runs completed and reported all official metrics. No
missing value was imputed as zero; future missing values remain N/A.

## Interpretation

1. **Reward premise fixed:** unlike the earlier local-reward centralized-Critic
   experiment, this run uses one shared team reward and one team-return target,
   so it is a faithful cooperative MAPPO test.
2. **Credit assignment remains weak:** the same scalar joint advantage is
   broadcast across 20 local Actor decisions. Global information can improve a
   baseline without identifying which local action caused the team outcome.
3. **Joint-state diversity is small:** each 8-worker/300 s generation supplies
   only 160 unique global states. Adding workers would change the batch and the
   comparison while not solving the underlying credit-assignment problem.

The short-run evidence therefore supports freezing this vanilla shared-Actor,
shared-advantage MAPPO path. A future difference-reward, counterfactual, or
value-decomposition experiment would be a different credit-assignment method,
not a claim that more vanilla MAPPO training was justified.

## Verification and artifacts

- Full repository tests: `510 passed, 703 subtests passed`.
- MAPPO-only tests after the paired-evaluator fix: `299 passed`.
- The evaluator now treats `algorithm_variant` and `critic_scope` as explicit
  comparison axes while continuing to reject differences in shared objective,
  seeds, episode/generation, schemas, and hyperparameters.
- Evaluation JSON SHA-256:
  - cooperative IPPO: `8eac894c048cc09a91887ebb1b4bf9a9f4da3e2521c3570dfcb41125e293aa73`
  - cooperative MAPPO: `30557fbb401ccd3ee149aec47aee7d2071f84882e1b485deb96ba9e5f36e63a6`
  - paired report: `c6d51becd62f11a63c068b313670c383cf78fd82bcfa4435e162ecf0c88420fd`

Known upstream observations were not modified: TLS 891 reports a missing green
phase, and SUMO emits emergency-braking warnings. Unrelated CoLight jobs
overlapped some runs, so wall-clock throughput is not compared; simulation
metrics, seeds, ports, processes, and output directories were isolated.

No files were staged, committed, pushed, or uploaded to GitHub.
