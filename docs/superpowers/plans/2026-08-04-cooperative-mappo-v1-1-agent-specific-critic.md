# Cooperative MAPPO-v1.1 Agent-Specific Critic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a paper-guided, owner-conditioned centralized Critic to cooperative MAPPO while keeping the shared reward and decentralized IPPO-v8 Actor unchanged.

**Architecture:** Reuse `IsomorphicContextCritic` as `V_i(s_global,o_i,id_i)`, add a model-version-derived value-semantics flag, and route cooperative rollout/GAE/trainer validation through per-owner values. Preserve the old owner-invariant cooperative model and checkpoint path verbatim.

**Tech Stack:** Python 3, PyTorch, NumPy, pytest, SUMO Protocol 2.0.

**Design spec:** `docs/superpowers/specs/2026-08-04-cooperative-mappo-v1-1-agent-specific-critic-design.md`

---

### Task 1: Configuration and model-version contract

**Files:**
- Modify: `algorithms/mappo/config.py`
- Modify: `algorithms/mappo/train.py`
- Test: `algorithms/mappo/test_config.py`
- Test: `algorithms/mappo/test_train.py`

- [ ] **Step 1: Write failing configuration tests**

Add tests that construct `cooperative_joint_owner_conditioned_v1` only with
`shared_team/team_return/shared`, assert `requires_shared_values is False`,
assert old global `cooperative_joint_v1` remains `True`, and assert the CLI
accepts the new model version.

- [ ] **Step 2: Run RED**

Run:

```bash
python3 -m pytest algorithms/mappo/test_config.py algorithms/mappo/test_train.py -q
```

Expected: collection or assertions fail because the new constant/property and
CLI choice do not exist.

- [ ] **Step 3: Implement the minimal configuration contract**

Add:

```python
COOPERATIVE_OWNER_CONDITIONED_MODEL_VERSION = (
    "cooperative_joint_owner_conditioned_v1"
)
COOPERATIVE_MODEL_VERSIONS = frozenset(
    {COOPERATIVE_MODEL_VERSION, COOPERATIVE_OWNER_CONDITIONED_MODEL_VERSION}
)
```

Map the new version to Actor variant `shared`, allow either cooperative version
for `shared_team`, reject either for local reward, and add:

```python
@property
def requires_shared_values(self) -> bool:
    return (
        self.reward_scope == REWARD_SCOPE_SHARED_TEAM
        and self.critic_scope == "global"
        and self.model_version == COOPERATIVE_MODEL_VERSION
    )
```

Add the model version to the training parser choices.  Do not change any PPO
default.

- [ ] **Step 4: Run GREEN**

Run the Step 2 command.  Expected: all selected tests pass.

### Task 2: Owner-conditioned cooperative Critic

**Files:**
- Modify: `algorithms/mappo/models.py`
- Test: `algorithms/mappo/test_models.py`

- [ ] **Step 1: Write failing model tests**

Construct local/global v1.1 policies with identical seeds and assert:

```python
assert isinstance(global_policy.critic, IsomorphicContextCritic)
assert list(local_policy.critic.state_dict()) == list(
    global_policy.critic.state_dict()
)
assert sum(p.numel() for p in local_policy.critic.parameters()) == 69121
assert sum(p.numel() for p in global_policy.critic.parameters()) == 69121
```

With deterministic non-zero weights, assert a shared global state evaluated for
owner 0 and owner 1 can produce different values, and changing an unmasked
remote row changes owner 0's value.  Retain the Actor signature/global-state
isolation assertions.

- [ ] **Step 2: Run RED**

Run:

```bash
python3 -m pytest algorithms/mappo/test_models.py -q
```

Expected: new v1.1 routing assertion fails because the policy does not recognize
the new model version.

- [ ] **Step 3: Route only v1.1 to the existing isomorphic context Critic**

In `MAPPOPolicy`, keep `cooperative_joint_v1 -> IsomorphicTeamValueCritic` and
add `cooperative_joint_owner_conditioned_v1 -> IsomorphicContextCritic`.
Do not edit either Critic architecture and do not touch Actor construction.

- [ ] **Step 4: Run GREEN and Actor parity**

Run:

```bash
python3 -m pytest algorithms/mappo/test_models.py algorithms/mappo/test_ippo_parity.py -q
```

Expected: all selected tests pass.

### Task 3: Per-owner joint values and GAE

**Files:**
- Modify: `algorithms/mappo/controller.py`
- Modify: `algorithms/mappo/parallel_train.py`
- Test: `algorithms/mappo/test_protocol.py`
- Test: `algorithms/mappo/test_joint_rollout.py`
- Test: `algorithms/mappo/test_batch_builder.py`

- [ ] **Step 1: Write failing rollout/controller tests**

Add a v1.1 cooperative controller fixture whose value spy returns the owner
index.  Assert a joint transition stores distinct ordered `values` and
`next_values` while keeping one literal team reward, one global state, aligned
applied phases, uniform terminal/truncated flags, and one policy generation.

- [ ] **Step 2: Write failing per-owner GAE tests**

Create a two-step v1.1 timeline with shared rewards but different owner value
sequences.  Compute the expected arrays by calling `compute_gae` once per owner
and assert batch row order is `[joint0-owner0, joint0-owner1, ...]`.  Add true
terminal and time-limit truncation cases.

- [ ] **Step 3: Run RED**

Run:

```bash
python3 -m pytest algorithms/mappo/test_protocol.py algorithms/mappo/test_joint_rollout.py algorithms/mappo/test_batch_builder.py -q
```

Expected: v1.1 global construction rejects differing owner values or broadcasts
owner 0's value and GAE.

- [ ] **Step 4: Implement semantic routing**

Replace every cooperative `critic_scope == "global"` inference that controls
value equality with `config.requires_shared_values`:

- construct `JointExecutionAlignedRollout(require_shared_values=...)`;
- evaluate one value and broadcast only in old v1 mode;
- otherwise evaluate every owner in fixed intersection order with one batched
  `policy.value` call; do not encode the same global state in 20 Python calls;
- in `_build_shared_team_rows`, use scalar team GAE only in old v1 mode and
  existing per-owner GAE logic otherwise;
- in worker/timeline validation, compare the stored flag with the derived config
  property.

Do not change requested/applied alignment or incomplete-worker rejection.

- [ ] **Step 5: Run GREEN**

Run the Step 3 command.  Expected: all selected tests pass.

### Task 4: Trainer invariants and diagnostics

**Files:**
- Modify: `algorithms/mappo/trainer.py`
- Test: `algorithms/mappo/test_trainer.py`

- [ ] **Step 1: Write failing trainer tests**

For v1.1, create one repeated global state with the complete owner set and
different old values, advantages, and returns.  Assert update accepts it and
reports two unique Critic inputs for two owners.  Independently assert missing
owners, duplicate owners, differing global states, and differing agent masks
still fail fast.  Keep the old v1 test proving broadcast targets must be equal.

- [ ] **Step 2: Run RED**

Run:

```bash
python3 -m pytest algorithms/mappo/test_trainer.py -q
```

Expected: owner-specific targets fail with `advantage differs across owners`.

- [ ] **Step 3: Split structural and broadcast validation**

Change `_validate_shared_global_joint_targets` into a cooperative joint-row
validator with parameter `require_shared_targets`.  Always validate complete
owners, shared global observations, and shared masks.  Validate equal values,
returns, and advantages only when the flag is true.  Set
`owner_conditioned_critic=not config.requires_shared_values` in batch
diagnostics.  Preserve detached advantages and separate optimizers.

- [ ] **Step 4: Run GREEN**

Run the Step 2 command.  Expected: all selected tests pass.

### Task 5: Strict checkpoint and CLI recovery

**Files:**
- Modify: `algorithms/mappo/checkpoint.py`
- Test: `algorithms/mappo/test_checkpoint.py`
- Test: `algorithms/mappo/test_train.py`

- [ ] **Step 1: Write failing recovery tests**

Save a v1.1 checkpoint after one Actor/Critic optimizer step and restore into
fresh objects.  Assert exact equality of model tensors, optimizer states,
episode, policy generation, seed range, schemas, model version, and RNG state.
Assert loading v1 into v1.1 and v1.1 into v1 fails before any tensor or optimizer
mutation.

- [ ] **Step 2: Run RED**

Run:

```bash
python3 -m pytest algorithms/mappo/test_checkpoint.py algorithms/mappo/test_train.py -q
```

Expected: metadata validation rejects the new cooperative model version.

- [ ] **Step 3: Generalize cooperative metadata validation**

Use `COOPERATIVE_MODEL_VERSIONS` wherever checkpoint validation currently
requires or forbids only `COOPERATIVE_MODEL_VERSION`.  Keep strict
`model_version` equality in `_validate_metadata`; do not add migration or
partial loading.

- [ ] **Step 4: Run GREEN**

Run the Step 2 command.  Expected: all selected tests pass.

### Task 6: Regression, smoke, and paired short screen

**Files:**
- Update after evidence: `algorithms/mappo/说明文档.md`
- Create after evidence: `algorithms/mappo/runs/cooperative_mappo_v1_1/SMOKE_REPORT.md`
- Create after evidence: `algorithms/mappo/runs/cooperative_mappo_v1_1/PAIRED_SHORT_REPORT.md`

- [ ] **Step 1: Run the full MAPPO suite**

```bash
python3 -m pytest algorithms/mappo -q
```

Expected: zero failures.

- [ ] **Step 2: Run IPPO/evaluation regressions**

Use the established repository commands for IPPO v8 controller/checkpoint and
unified evaluation tests.  Expected: zero failures and no modified IPPO files.

- [ ] **Step 3: Run a 4-intersection smoke**

Run one short random-init v1.1 generation with 4 intersections.  Verify the
checkpoint restores completely; transitions are execution-aligned; global
states affect Critic values; owner values/advantages are not forced equal; no
worker batch is incomplete; no collision is reported.

- [ ] **Step 4: Run the gated 20-intersection screen**

Only if Steps 1-3 pass, run old v1 versus v1.1 with 8 workers, identical
training/evaluation seed schedules, three training seeds, and no more than
32 episodes per seed.  Do not start ep160.

- [ ] **Step 5: Report without staging, committing, or pushing**

Record exact commands, checkpoint SHA-256 values, policy generations, consumed
seed ranges, complete episode counts, paired metrics/confidence intervals,
advantage diagnostics, collisions, failures, and `N/A` fields.  Run
`git status --short` and preserve all unrelated/untracked files.

## What already exists

- `IsomorphicContextCritic` already implements the required local/global
  parameter-isomorphic `V_i(s,o_i,id_i)` architecture; v1.1 only adds routing.
- `JointExecutionAlignedRollout(require_shared_values=False)` already accepts
  distinct owner values while preserving atomic action application and reward
  broadcast.
- The cooperative local-Critic branch in `_build_shared_team_rows` already
  computes GAE per owner; v1.1 reuses it for owner-conditioned global values.
- Strict model-version and configuration checks already protect checkpoint
  loading; validation only needs to recognize the second cooperative version.
- Existing Actor isolation, worker generation, incomplete-batch, terminal,
  truncation, and checkpoint tests remain the regression oracle.

## NOT in scope

- ValueNorm/PopArt: deferred to v1.2 so owner conditioning has an isolated
  causal result.
- PPO epoch, clip, minibatch, or learning-rate tuning: deferred to v1.3.
- Actor residual heads, per-intersection policies, recurrent networks, GNNs,
  reward changes, or difference rewards: these would change a second mechanism.
- SUMO network, routes, tlLogic, traffic demand, or upstream Protocol control.
- Git staging, commits, pushes, PRs, releases, or deployment.

## Test coverage diagram

```text
CLI/config
  +-- old cooperative v1 + global ----------> shared scalar values [existing + regression]
  +-- v1.1 + shared_team/team_return --------> owner values [new]
  +-- v1.1 + local reward -------------------> reject [new]

Controller joint step
  +-- requested actions -> applied alignment -> one atomic joint [existing]
  +-- old v1 -> one Critic row -> broadcast value [regression]
  +-- v1.1 -> one batched N-owner Critic call -> ordered values [new]
  +-- terminal -> next value ignored [new + regression]
  +-- time limit -> per-owner next value bootstrap [new]
  +-- worker/action failure -> discard incomplete batch [regression]

Batch/trainer
  +-- complete owner set + shared state/mask ----------------> accept [new]
  +-- missing/duplicate owner or mismatched state/mask ------> reject [new]
  +-- old v1 differing value/return/advantage ----------------> reject [regression]
  +-- v1.1 differing value/return/advantage ------------------> accept [new]
  +-- Actor loss uses detached A_i and local tensors only ----> assert [new]

Checkpoint
  +-- v1 -> v1 exact restore ---------------------------------> pass [regression]
  +-- v1.1 -> v1.1 full restore ------------------------------> pass [new]
  +-- v1 <-> v1.1 cross-load ---------------------------------> reject pre-mutation [new]
```

## Failure modes

| Failure | Guard/test | Observable result |
|---|---|---|
| v1.1 accidentally broadcasts owner 0 value | controller spy and per-owner GAE tests | Test failure before training |
| Partial or duplicated owner set | trainer/timeline validation | Worker batch rejected |
| Actor sees global tensor | Actor signature and state-perturbation tests | Test failure |
| True terminal bootstraps value | literal sentinel-next-value test | Test failure |
| Time-limit loses bootstrap | per-owner truncation test | Test failure |
| Old ep160 checkpoint loads into v1.1 | cross-version pre-mutation test | Compatibility error |
| Repeated 20x Critic encoding | batched-call count assertion | Test failure |
| SUMO worker/action alignment failure | existing atomic rollout guards | Entire worker/batch discarded |

## Parallelization

Sequential implementation, no parallelization opportunity.  Configuration,
model routing, controller values, GAE, trainer validation, and checkpoint
metadata are one value-semantics chain and modify the same `algorithms/mappo`
module.  Parallel edits would increase merge and semantic mismatch risk.

## Implementation Tasks

- [ ] **T1 (P1)** — Add the v1.1 configuration/model-version contract and CLI.
- [ ] **T2 (P1)** — Route v1.1 to the existing owner-conditioned Critic.
- [ ] **T3 (P1)** — Batch owner values and compute shared-reward GAE per owner.
- [ ] **T4 (P1)** — Separate cooperative structural validation from old scalar-target validation.
- [ ] **T5 (P1)** — Prove strict full checkpoint restore and cross-version rejection.
- [ ] **T6 (P1)** — Run regression, smoke, and gated paired short experiments.

## GSTACK REVIEW REPORT

| Review | Trigger | Why | Runs | Status | Findings |
|--------|---------|-----|------|--------|----------|
| CEO Review | `/plan-ceo-review` | Scope & strategy | 0 | N/A | Direction already approved in conversation |
| Codex Review | `/codex review` | Independent second opinion | 0 | N/A | Same-model outside voice skipped |
| Eng Review | `/plan-eng-review` | Architecture & tests | 1 | CLEAR | Scope accepted; batched Critic evaluation added |
| Design Review | `/plan-design-review` | UI/UX gaps | 0 | N/A | No UI scope |
| DX Review | `/plan-devex-review` | Developer experience gaps | 0 | N/A | No new developer-facing artifact |

**VERDICT:** ENG CLEARED — ready to implement under the approved full-chain scope.

NO UNRESOLVED DECISIONS
