# Cooperative MAPPO-v1.1 Agent-Specific Critic Design

## Status and scope

This specification defines the first paper-guided correction after the frozen
`cooperative_joint_v1` ep160 baseline.  It changes only the centralized value
function and the value-dependent GAE path.  It does not change the shared team
reward, decentralized Actor, observation schema, candidate-phase semantics,
action mask, execution alignment, PPO hyperparameters, workers, SUMO network,
traffic demand, or evaluation protocol.

The old ep160 run remains the immutable `MAPPO-v1 team-scalar baseline`.  The
new model version is `cooperative_joint_owner_conditioned_v1` and is called
`MAPPO-v1.1-AS` in reports.  It starts from random initialization and cannot
resume a `cooperative_joint_v1` checkpoint.

## Paper and official-code audit

Primary references:

- Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent
  Games*: <https://arxiv.org/abs/2103.01955>
- Official implementation: <https://github.com/marlbenchmark/on-policy>
- Official trainer:
  <https://github.com/marlbenchmark/on-policy/blob/main/onpolicy/algorithms/r_mappo/r_mappo.py>
- Official ValueNorm:
  <https://github.com/marlbenchmark/on-policy/blob/main/onpolicy/utils/valuenorm.py>

| Concern | Paper/official behavior | Current cooperative v1 | v1.1 decision |
|---|---|---|---|
| Cooperative objective | Shared reward and team return | Shared mean v5a team reward and team return | Keep unchanged |
| CTDE boundary | Actor receives local observation; Critic receives centralized input | Correct | Keep and regression-test |
| Critic representation | Agent-specific global state or feature-pruned state is recommended | One owner-invariant pooled value `V(s)` | Use `V_i(s,o_i,id_i)` |
| Value target | A value row is evaluated for each agent/sample | One value is evaluated and broadcast to 20 owners | Evaluate and bootstrap each owner separately |
| Value normalization | Official MAPPO supports and recommends ValueNorm/PopArt | Absent; only advantages are normalized | Defer to isolated v1.2 ablation |
| PPO data reuse | Official code exposes `num_mini_batch`; paper warns against excessive reuse | Fixed size 128 gives about 25 minibatches and 100 updates/generation | Defer to isolated v1.3 ablation |
| Parameter sharing | Official default shares policy parameters | Shared Actor | Keep unchanged |
| Recurrent policy | Optional, environment-dependent | Feed-forward | Keep unchanged for causal isolation |

This audit means the v1 ep160 result is valid evidence about the frozen
team-scalar implementation, not an upper bound for MAPPO.  v1.1 deliberately
does not bundle ValueNorm or PPO tuning so its result remains attributable to
agent-specific centralized value inputs.

## Model definition

For owner `i`, the Actor remains:

```text
pi_shared(a_i | o_i, candidate_phase_features_i, action_mask_i)
```

The Actor API contains no global-state parameter.  No Critic tensor is used in
deterministic evaluation.

The v1.1 Critic is:

```text
e_j       = MLP_row(o_j)                         # [B, N, H]
g         = masked_mean_j(e_j)                  # [B, H]
l_i       = e_i                                 # [B, H]
id_i      = one_hot(i, N)                       # [B, N]
V_i       = MLP_value(concat(l_i, g, id_i))     # [B, 1]
```

With `obs_dim=132`, `N=20`, and `H=128`, tensor shapes are:

- row encoder `Linear(132,128) -> Tanh -> Linear(128,128) -> Tanh`;
- value head `Linear(276,128) -> Tanh -> Linear(128,1)`;
- total Critic parameters: `69,121`.

The existing `IsomorphicContextCritic` already implements this architecture.
Its `local` control uses `concat(l_i,l_i,id_i)` and its `global` arm uses
`concat(l_i,g,id_i)`.  Both arms have exactly the same named parameter tensors
and parameter count; only the source of the context slot differs.

The old `IsomorphicTeamValueCritic` remains loadable for
`cooperative_joint_v1` checkpoints and is not modified.

## Reward, return, and gradient paths

Every owner still receives the exact same literal team reward at a joint step.
For each worker timeline and owner, GAE is computed independently using the
shared reward sequence and that owner's value sequence:

```text
delta_i,t = r_team,t + gamma * V_i,t+1 * bootstrap_mask - V_i,t
A_i       = GAE(delta_i)
R_i       = A_i + V_i
```

True terminal transitions ignore `V_i,t+1`; time-limit truncations bootstrap
it.  Requested actions are still transitioned only after exact applied-phase
confirmation.

Gradient isolation is mandatory:

```text
team reward -> per-owner GAE -> detached A_i -> PPO Actor loss -> Actor only
team reward -> per-owner lambda return R_i -> Huber value loss -> Critic only
global state -----------------------------------------------> Critic only
local observation + phase features + mask ------------------> Actor only
```

The shared reward does not imply identical advantages.  Different owner
baselines are permitted; at a full Monte Carlo terminal their undiscounted
team-return target converges, while bootstrapped lambda returns can differ.

## Configuration and compatibility contract

Add `COOPERATIVE_OWNER_CONDITIONED_MODEL_VERSION` with value
`cooperative_joint_owner_conditioned_v1`.  Both cooperative model versions
require:

- `reward_scope=shared_team`;
- `critic_target_scope=team_return`;
- `actor_variant=shared`.

Expose a derived configuration property `requires_shared_values`:

```text
True  only for cooperative_joint_v1 + global Critic
False for cooperative_joint_owner_conditioned_v1
False for local Critic and legacy local-reward objectives
```

All rollout, batch, trainer, and diagnostic branching must use this semantic
property instead of inferring value semantics from `critic_scope == global`.

Checkpoint format need not change because `model_version`, the complete config,
and configuration signature already distinguish the architectures.  Strict
loading must reject v1/v1.1 cross-loads before mutating the policy or optimizer.
A v1.1 round trip must restore Actor, Critic, both optimizers, episode, policy
generation, schemas, training seed range, critical config, and RNG state.

## Joint-rollout and batch invariants

In both cooperative modes, every joint step must still contain exactly one row
for every owner in fixed intersection order, with identical global state,
agent mask, team reward, timestamps, done flags, and policy generation.

Only v1 team-scalar mode requires identical current values, next values,
advantages, and lambda returns across owners.  v1.1 requires finite per-owner
values and permits those four fields to differ.

The controller evaluates the v1.1 Critic once per owner.  The batch builder
computes GAE once per owner.  Diagnostics must report owner-conditioned Critic
inputs, so one joint state with 20 owners counts as 20 Critic inputs rather than
one.

## Verification and experiment gates

Required before any training:

1. Actor isolation: changing non-owner/global state cannot change Actor logits;
2. owner sensitivity: same global state with different owner indices can
   produce different values;
3. global sensitivity: changing a valid remote intersection can change `V_i`;
4. local/global parameter-isomorphism assertion;
5. per-owner GAE, true-terminal, and truncation bootstrap tests;
6. same-generation and complete-worker batch validation;
7. old v1 checkpoint round trip plus new v1.1 full round trip and cross-load
   rejection;
8. complete MAPPO regression suite and IPPO evaluation-chain regression;
9. 4-intersection smoke with no invalid transition or dropped worker.

Only after those gates pass may a 20-intersection screen run.  The first screen
uses 8 workers, three training seeds, and matched v1/v1.1 arms for at most
32 episodes per seed.  Training and evaluation seeds are disjoint.  The same
held-out evaluation seeds and evaluation code are used for both arms.

Promotion requires a consistent improvement in throughput/arrivals or waiting
without a material regression in the other, no SUMO collision, no incomplete
batch, and healthy advantage/gradient diagnostics.  Failure freezes v1.1; it
does not authorize more epochs, ValueNorm, reward changes, or Actor changes in
the same experiment.

