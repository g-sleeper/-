# CityPulse Cooperative MAPPO-v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the incorrectly labelled local-reward centralized-critic path with a separately versioned cooperative MAPPO path using atomic 20-intersection joint steps, one shared team reward, decentralized IPPO-v8 Actors, and a centralized team-value Critic.

**Architecture:** Preserve the current CC-IPPO code and artifacts as legacy evidence. Add a shared-reward objective schema, aggregate synchronized raw v5a results into one team reward, wrap the 20 execution-aligned agent samples in an atomic joint transition, and build MAPPO GAE once on the joint timeline. Keep a parameter-isomorphic local-context Critic for the shared-reward cooperative IPPO control.

**Tech Stack:** Python 3.10, PyTorch, NumPy, pytest, CityPulse Protocol 2.0, existing SUMO worker runner.

## Global Constraints

- Work only in `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo` on `codex/mappo-v1`.
- Do not modify the verified IPPO workspace or implementation.
- Do not modify SUMO network, routes, tlLogic, traffic demand, or upstream control code.
- Do not commit, push, create a PR, or upload without explicit user permission.
- Apply strict TDD: each production behavior requires a failing test observed before implementation.
- Actor inference consumes only the IPPO-v8 local observation, candidate-phase features, and local action mask.
- Preserve ETA buckets, candidate-phase semantics, v5a component weights, 15-second action period, action mask, requested/applied alignment, PPO hyperparameters, worker count of 8, and evaluation definitions.
- Cooperative MAPPO uses `mean(all raw v5a rewards)`, followed by one clip to `[-3, 1]`, and broadcasts the result.
- Every cooperative joint step contains exactly all configured intersections in fixed order; a partial group invalidates the worker.
- Worker failure or incomplete batch prevents the central learner update.
- True terminal does not bootstrap; time-limit truncation bootstraps but terminates the GAE trace.
- Training and evaluation seeds cannot overlap; missing evaluation values remain `N/A`.
- Vanilla cooperative MAPPO starts randomly; IPPO initialization is a separately labelled transfer experiment.
- Do not start long training. Stop after unit/regression tests, 4-TLS smoke, and 20-TLS 8-worker short smoke.

---

### Task 1: Objective schema and unambiguous algorithm labels

**Files:**
- Modify: `algorithms/mappo/config.py`
- Modify: `algorithms/mappo/test_config.py`

**Interfaces:**
- Produces: `COOPERATIVE_MODEL_VERSION`, `REWARD_SCOPE_LOCAL`, `REWARD_SCOPE_SHARED_TEAM`, `TEAM_REWARD_SCHEMA`, `JOINT_STEP_SCHEMA`, `algorithm_label(config) -> str`.
- Extends: `MAPPOConfig.reward_scope`, `team_reward_schema`, `joint_step_schema`, `critic_target_scope`.

- [ ] **Step 1: Write failing config tests**

Add literal behavior tests:

```python
def test_shared_reward_scope_changes_configuration_signature() -> None:
    local = MAPPOConfig(("demo_1", "demo_2"), reward_scope="local")
    shared = MAPPOConfig(
        ("demo_1", "demo_2"),
        model_version=COOPERATIVE_MODEL_VERSION,
        reward_scope="shared_team",
        critic_target_scope="team_return",
    )
    assert configuration_signature(local) != configuration_signature(shared)


@pytest.mark.parametrize(
    ("reward_scope", "critic_scope", "expected"),
    [
        ("local", "local", "ippo_local_reward"),
        ("local", "global", "cc_ippo_local_reward"),
        ("shared_team", "local", "cooperative_ippo"),
        ("shared_team", "global", "cooperative_mappo"),
    ],
)
def test_algorithm_label_is_derived_from_reward_and_critic_scope(
    reward_scope: str, critic_scope: str, expected: str
) -> None:
    config = MAPPOConfig(
        ("demo_1", "demo_2"),
        model_version=(
            COOPERATIVE_MODEL_VERSION
            if reward_scope == "shared_team"
            else MAPPO_V1_MODEL_VERSION
        ),
        reward_scope=reward_scope,
        critic_scope=critic_scope,
        critic_target_scope=(
            "team_return" if reward_scope == "shared_team" else "local_return"
        ),
    )
    assert algorithm_label(config) == expected


def test_shared_reward_requires_team_return_target() -> None:
    with pytest.raises(ValueError, match="shared_team requires team_return"):
        MAPPOConfig(
            ("demo_1",),
            reward_scope="shared_team",
            critic_target_scope="local_return",
        )
```

- [ ] **Step 2: Run RED**

Run: `python3 -m pytest algorithms/mappo/test_config.py -q`

Expected: import/constructor failures because the new objective fields and `algorithm_label` do not exist.

- [ ] **Step 3: Implement the minimal schema**

Use these exact values:

```python
REWARD_SCOPE_LOCAL = "local"
REWARD_SCOPE_SHARED_TEAM = "shared_team"
TEAM_REWARD_SCHEMA = "v5a_team_mean_raw_then_clip_v1"
JOINT_STEP_SCHEMA = "synchronized_all_intersections_v1"
COOPERATIVE_MODEL_VERSION = "cooperative_joint_v1"
```

`MAPPOConfig` defaults remain legacy-compatible (`reward_scope="local"`, `critic_target_scope="local_return"`). Register `COOPERATIVE_MODEL_VERSION` as a shared-Actor model. When `reward_scope="shared_team"`, require both `model_version=COOPERATIVE_MODEL_VERSION` and `critic_target_scope="team_return"`; expose the team and joint schema through the dataclass so `configuration_signature()` hashes them.

- [ ] **Step 4: Run GREEN and regression**

Run: `python3 -m pytest algorithms/mappo/test_config.py algorithms/mappo/test_ippo_parity.py -q`

Expected: all selected tests pass.

- [ ] **Step 5: Record status without committing**

Run: `git status --short -- algorithms/mappo/config.py algorithms/mappo/test_config.py`

Record the RED and GREEN commands in the SDD task report. Do not stage or commit.

---

### Task 2: Shared v5a team-reward aggregation

**Files:**
- Modify: `algorithms/mappo/reward.py`
- Create: `algorithms/mappo/test_team_reward.py`

**Interfaces:**
- Consumes: `V5ARewardResult`, `normalize_reward`.
- Produces: immutable `TeamRewardResult` and `aggregate_team_reward(results, intersection_ids, window_start_s, window_end_s)`.

- [ ] **Step 1: Write failing team-reward tests**

Construct two literal `V5ARewardResult` fixtures with raw values `-4.0` and `2.0`. Assert:

```python
team = aggregate_team_reward(
    {"demo_1": first, "demo_2": second},
    ("demo_1", "demo_2"),
    window_start_s=5.0,
    window_end_s=20.0,
)
assert team.raw_reward == pytest.approx(-1.0)
assert team.reward == pytest.approx(-1.0)
assert team.per_intersection_raw_rewards == (-4.0, 2.0)
assert team.window_start_s == 5.0
assert team.window_end_s == 20.0
```

Add separate tests proving:

- raw mean is clipped once after aggregation (`-8.0` and `-4.0` yields `-3.0`);
- changing `demo_2.raw_reward` changes the single team reward;
- missing, extra, or duplicate intersections raise `ValueError`;
- unequal `observed_seconds` or a non-positive window raises `ValueError`;
- aggregated component values are hand-derived means.

- [ ] **Step 2: Run RED**

Run: `python3 -m pytest algorithms/mappo/test_team_reward.py -q`

Expected: collection fails because `TeamRewardResult` and `aggregate_team_reward` do not exist.

- [ ] **Step 3: Implement immutable result and exact aggregation**

```python
@dataclass(frozen=True)
class TeamRewardResult:
    reward: float
    raw_reward: float
    components: dict[str, float]
    per_intersection_raw_rewards: tuple[float, ...]
    observations: int
    observed_seconds: float
    window_start_s: float
    window_end_s: float
    schema: str
```

Validate exact key equality and fixed order. Compute all component means and the raw mean with `np.mean`; call `normalize_reward()` exactly once on the team raw value. Reject non-finite values and inconsistent durations/observation counts.

- [ ] **Step 4: Run GREEN and local reward regression**

Run: `python3 -m pytest algorithms/mappo/test_team_reward.py algorithms/mappo/test_reward.py -q`

Expected: all selected tests pass and existing local v5a outputs remain unchanged.

- [ ] **Step 5: Record status without committing**

Run: `git diff -- algorithms/mappo/reward.py algorithms/mappo/test_team_reward.py`

Store the diff path in the task report; do not stage or commit.

---

### Task 3: Parameter-isomorphic local/global team-value Critics

**Files:**
- Modify: `algorithms/mappo/models.py`
- Modify: `algorithms/mappo/test_models.py`

**Interfaces:**
- Produces: `IsomorphicTeamValueCritic(obs_dim, num_agents, context_scope, hidden_dim)`.
- Global context produces owner-independent `V(s_global)`; local context produces `V_i(o_i)` with identical parameter tensor shapes.

- [ ] **Step 1: Write failing model tests**

Add tests with deterministic non-zero weights proving:

```python
def test_global_team_value_is_independent_of_owner() -> None:
    critic = IsomorphicTeamValueCritic(2, 2, "global", hidden_dim=4)
    _set_deterministic_nonzero_weights(critic)
    state = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])
    mask = torch.tensor([[True, True]])
    first = critic(state, mask, torch.tensor([0]))
    second = critic(state, mask, torch.tensor([1]))
    torch.testing.assert_close(first, second, rtol=0, atol=0)
```

Add separate tests proving remote-agent sensitivity in global mode, remote-agent insensitivity in local mode, masked rows are ignored, and:

```python
assert {
    name: tuple(value.shape) for name, value in local.state_dict().items()
} == {
    name: tuple(value.shape) for name, value in global_.state_dict().items()
}
assert sum(p.numel() for p in local.parameters()) == sum(
    p.numel() for p in global_.parameters()
)
```

Retain the existing Actor isolation test and add a signature assertion that Actor `forward` has no global input.

- [ ] **Step 2: Run RED**

Run: `python3 -m pytest algorithms/mappo/test_models.py -q`

Expected: import failure for `IsomorphicTeamValueCritic`.

- [ ] **Step 3: Implement the isomorphic Critic**

Use one shared two-layer Tanh row encoder and one `hidden_dim -> hidden_dim -> 1` value head. Compute encoded rows once. Local context selects the owner row; global context uses the masked mean. Do not concatenate owner identity in global mode, so changing `agent_index` cannot change `V(s)`.

Wire the new cooperative model version in `MAPPOPolicy` while leaving legacy `AgentConditionedCritic` loadable for old CC-IPPO checkpoints.

- [ ] **Step 4: Run GREEN and Actor parity**

Run: `python3 -m pytest algorithms/mappo/test_models.py algorithms/mappo/test_ippo_parity.py -q`

Expected: all selected tests pass.

- [ ] **Step 5: Record status without committing**

Run: `git status --short -- algorithms/mappo/models.py algorithms/mappo/test_models.py`

Do not stage or commit.

---

### Task 4: Atomic joint transition schema

**Files:**
- Create: `algorithms/mappo/joint_rollout.py`
- Create: `algorithms/mappo/test_joint_rollout.py`
- Reuse: `algorithms/mappo/rollout.py`

**Interfaces:**
- Produces: `JointPendingTransition`, `JointTransition`, `JointExecutionAlignedRollout`.
- `JointTransition.agent_transitions` is a fixed-order tuple of existing execution-aligned `Transition` values. Global MAPPO requires their current and next values to be identical; local cooperative IPPO permits owner-local values while retaining one shared reward and atomic group.

- [ ] **Step 1: Write failing joint-rollout tests**

Using two agents, assert:

- `begin()` rejects missing, duplicate, out-of-order agent indices, differing decision times, differing global states, values, and policy generations;
- `confirm_applied(agent_index, phase, time)` delegates exact requested/applied validation;
- `complete()` cannot run until every requested phase is confirmed;
- a mismatched applied phase invalidates the whole joint rollout;
- `complete()` broadcasts one literal team reward to every agent transition;
- joint terminal/truncated flags are uniform and mutually exclusive.

The main success assertion is:

```python
joint = rollout.complete(
    next_local_observations=(next_0, next_1),
    next_global_state=next_state,
    next_values=(0.75, 0.75),
    team_reward=-0.25,
    team_raw_reward=-0.25,
    window_end_s=20.0,
    terminated=False,
    truncated=False,
)
assert joint.joint_step_id == 3
assert tuple(item.reward for item in joint.agent_transitions) == (-0.25, -0.25)
assert tuple(item.next_value for item in joint.agent_transitions) == (0.75, 0.75)
```

- [ ] **Step 2: Run RED**

Run: `python3 -m pytest algorithms/mappo/test_joint_rollout.py -q`

Expected: collection fails because `joint_rollout.py` does not exist.

- [ ] **Step 3: Implement the atomic coordinator**

Keep the existing per-agent `ExecutionAlignedRollout` as the requested/applied state machine. The joint coordinator owns exactly `num_agents` child rollouts, validates group-level invariants before mutating them, completes into a temporary tuple, validates the complete tuple, and only then exposes the immutable `JointTransition`.

`JointTransition` stores `joint_step_id`, global/next-global state, fixed-order current/next Critic values, team reward/raw reward, window times, uniform done flags, generation, and fixed-order agent transitions. In global shared mode validate that all current values are equal and all next values are equal; expose those scalar values as `team_value` and `next_team_value` properties.

- [ ] **Step 4: Run GREEN and legacy rollout regression**

Run: `python3 -m pytest algorithms/mappo/test_joint_rollout.py algorithms/mappo/test_rollout.py -q`

Expected: all selected tests pass.

- [ ] **Step 5: Record status without committing**

Run: `git status --short -- algorithms/mappo/joint_rollout.py algorithms/mappo/test_joint_rollout.py`

Do not stage or commit.

---

### Task 5: Cooperative controller joint-step integration

**Files:**
- Modify: `algorithms/mappo/controller.py`
- Modify: `algorithms/mappo/test_protocol.py`
- Reuse: `algorithms/mappo/reward.py`, `algorithms/mappo/joint_rollout.py`

**Interfaces:**
- Shared mode returns `WorkerRollout.transitions` as `tuple[JointTransition, ...]`.
- Legacy local mode retains its current per-agent `Transition` behavior.

- [ ] **Step 1: Write failing Protocol tests**

Extend fixtures to two intersections and add tests proving:

- an all-eligible frame emits exactly two actions and begins one joint step;
- a frame where only one of two intersections is eligible raises a worker-invalidating error containing `partial joint eligibility`;
- both requested phases must be observed applied before joint completion;
- one applied mismatch invalidates the whole worker;
- a complete 15-second window produces one `JointTransition` with two agent samples and one identical reward;
- shared finish marks the whole final joint step terminal or truncated together;
- an unobserved or partially applied final joint step causes `finish()` to return `None`, so completed prefixes cannot be used from that worker.

- [ ] **Step 2: Run RED**

Run: `python3 -m pytest algorithms/mappo/test_protocol.py -q`

Expected: new shared-mode assertions fail because the controller still completes per intersection.

- [ ] **Step 3: Add a shared-mode branch without changing local mode**

At every Protocol frame compute the complete eligible tuple before choosing actions. In shared mode accept only zero eligible or all configured intersections. On an all-eligible boundary:

1. If a joint step is pending, verify every action was applied, finalize every local raw reward, call `aggregate_team_reward`, evaluate one next team value, and atomically complete it.
2. Build every local Actor input and choose all actions using the unchanged Actor.
3. Begin one joint pending object with a common decision time/global state/team value/generation.
4. Create one local v5a accumulator per intersection, all sharing the same window start.
5. Return all signal requests together.

During intermediate frames, observe all active accumulators with the same elapsed interval and confirm applied phases individually. At finish, return `None` if the joint group cannot be completed atomically.

- [ ] **Step 4: Run GREEN and controller regressions**

Run: `python3 -m pytest algorithms/mappo/test_protocol.py algorithms/mappo/test_reward.py algorithms/ippo/test_controller.py -q`

Expected: all selected tests pass; legacy IPPO behavior is unchanged.

- [ ] **Step 5: Record status without committing**

Run: `git diff --stat -- algorithms/mappo/controller.py algorithms/mappo/test_protocol.py`

Do not stage or commit.

---

### Task 6: Joint validation, MAPPO GAE, and learner targets

**Files:**
- Modify: `algorithms/mappo/parallel_train.py`
- Modify: `algorithms/mappo/trainer.py`
- Modify: `algorithms/mappo/test_batch_builder.py`
- Modify: `algorithms/mappo/test_parallel_train.py`
- Modify: `algorithms/mappo/test_trainer.py`

**Interfaces:**
- Produces: `validate_joint_timeline(joint_transitions, config)`.
- Extends `PPOBatch` with `joint_step_index` so diagnostics can distinguish joint values from repeated Actor rows.

- [ ] **Step 1: Write failing joint batch tests**

Build hand-authored two-step, two-agent joint fixtures and assert:

- missing/duplicate owner, mismatched state, reward, done flag, generation, or window invalidates the entire worker;
- global shared mode computes the hand-derived GAE once from reward `[1.0, 2.0]`, value `[0.2, 0.3]`, next value `[0.3, 0.4]`, then repeats each result exactly twice in fixed agent order;
- true terminal ignores literal next Critic values `(999.0, 999.0)`;
- time-limit truncation uses the provided next team value but stops recursion;
- `joint_step_index` equals `[0, 0, 1, 1]`;
- local-critic cooperative IPPO uses the same team rewards but its owner-local value sequences for per-agent GAE.

- [ ] **Step 2: Run RED**

Run: `python3 -m pytest algorithms/mappo/test_batch_builder.py algorithms/mappo/test_parallel_train.py -q`

Expected: failures because joint validation and `joint_step_index` do not exist.

- [ ] **Step 3: Implement strict joint validation and batch flattening**

Validate each worker before flattening. For `shared_team + global`, extract one reward/value/next-value/done sequence per worker, call `compute_gae()` once, and repeat each joint result for all fixed-order agent samples. For `shared_team + local`, run per-agent GAE using the same team reward sequence and owner-local baseline. Keep the current local-reward legacy builder isolated behind `reward_scope="local"`.

Reject `dropped_pending > 0` for shared mode and include reward/joint schemas in worker batch validation.

- [ ] **Step 4: Write and run failing learner tests**

Add a test that changes only a duplicated row's owner index in global MAPPO and asserts Critic values remain identical. Add a loss test with literal shared returns proving Critic loss reads team returns and Actor loss reads repeated team advantages while Actor input remains local.

Run: `python3 -m pytest algorithms/mappo/test_trainer.py -q`

Expected: the new shared-target assertions fail before trainer changes.

- [ ] **Step 5: Implement minimal learner/diagnostic changes**

Use `joint_step_index` to report unique joint samples and shared advantage statistics. Do not change PPO clip, learning rates, epochs, entropy, minibatch size, Huber delta, or gradient clipping.

- [ ] **Step 6: Run GREEN**

Run: `python3 -m pytest algorithms/mappo/test_batch_builder.py algorithms/mappo/test_parallel_train.py algorithms/mappo/test_trainer.py -q`

Expected: all selected tests pass.

- [ ] **Step 7: Record status without committing**

Run: `git diff --stat -- algorithms/mappo/parallel_train.py algorithms/mappo/trainer.py algorithms/mappo/test_batch_builder.py algorithms/mappo/test_parallel_train.py algorithms/mappo/test_trainer.py`

Do not stage or commit.

---

### Task 7: Checkpoint provenance, training labels, and legacy index

**Files:**
- Modify: `algorithms/mappo/checkpoint.py`
- Modify: `algorithms/mappo/test_checkpoint.py`
- Modify: `algorithms/mappo/train.py`
- Modify: `algorithms/mappo/test_train.py`
- Modify: `algorithms/mappo/说明文档.md`
- Create: `algorithms/mappo/runs/LEGACY_CC_IPPO_INDEX.md`
- Modify: `algorithms/mappo/HANDOFF.md`

**Interfaces:**
- Checkpoint metadata records `algorithm_variant`, `reward_scope`, `team_reward_schema`, `reward_aggregation`, `reward_clip_stage`, `critic_target_scope`, and `joint_step_schema`.

- [ ] **Step 1: Write failing checkpoint tests**

Add round-trip assertions for every new field. Add tests proving:

- a cooperative checkpoint refuses a local-reward expected config before loading model/optimizer state;
- a joint schema mismatch fails before SUMO startup;
- old format-v1 checkpoints are read as `cc_ippo_local_reward_v1` compatibility metadata;
- vanilla cooperative MAPPO refuses legacy Critic/optimizer resume;
- model, both optimizers, RNG, episode, generation, schemas, seed range, periods, worker count, and duration still round-trip.

- [ ] **Step 2: Run RED**

Run: `python3 -m pytest algorithms/mappo/test_checkpoint.py -q`

Expected: failures because the metadata fields and compatibility checks do not exist.

- [ ] **Step 3: Upgrade checkpoint metadata without rewriting old files**

Increment the checkpoint format for newly saved files. Parse format-v1 as legacy local reward; do not modify any existing `.pt`. Make compatibility validation run before `load_state_dict()` and optimizer restoration.

- [ ] **Step 4: Write failing training-label tests**

Assert train startup/log/checkpoint naming uses `cooperative_mappo` only for `shared_team + global`, `cooperative_ippo` for `shared_team + local`, and `cc_ippo_local_reward` for `local + global`. Assert seed-disjoint validation remains active.

Run: `python3 -m pytest algorithms/mappo/test_train.py -q`

Expected: new label assertions fail against the old unconditional `MAPPO-v1` strings.

- [ ] **Step 5: Implement labels and documentation provenance**

Derive all user-facing labels from `algorithm_label(config)`. Add a superseded banner to the old HANDOFF instead of deleting history. Write `LEGACY_CC_IPPO_INDEX.md` with original run paths, corrected semantic labels, known training/evaluation seeds, and existing checkpoint hashes; never rename, move, or rewrite legacy artifacts.

- [ ] **Step 6: Run GREEN**

Run: `python3 -m pytest algorithms/mappo/test_checkpoint.py algorithms/mappo/test_train.py algorithms/mappo/test_evaluate_checkpoint.py algorithms/mappo/test_evaluate_paired.py -q`

Expected: all selected tests pass.

- [ ] **Step 7: Record status without committing**

Run: `git status --short -- algorithms/mappo docs/superpowers`

Do not stage or commit.

---

### Task 8: Full verification and bounded smokes

**Files:**
- Modify only when a failing verification produces a minimal regression test first.
- Write outputs under a new `algorithms/mappo/runs/cooperative_mappo_v1/` directory.

**Interfaces:**
- Produces fresh unit/regression evidence and short smoke reports; no long checkpoint claim.

- [ ] **Step 1: Run MAPPO tests**

Run: `python3 -m pytest algorithms/mappo -q`

Expected: zero failures.

- [ ] **Step 2: Run IPPO and evaluation regressions**

Run: `python3 -m pytest algorithms/ippo algorithms/evaluation algorithms/mappo -q`

Expected: zero failures.

- [ ] **Step 3: Compile the package**

Run: `python3 -m compileall -q algorithms/mappo`

Expected: exit code 0 with no error output.

- [ ] **Step 4: Run 4-TLS smoke**

Run:

```bash
python3 -m algorithms.mappo.train \
  --model-version cooperative_joint_v1 \
  --reward-scope shared_team \
  --critic-scope global \
  --intersections 4 \
  --episodes 1 \
  --workers 1 \
  --duration 120 \
  --base-seed 95201 \
  --checkpoint-every 1 \
  --save algorithms/mappo/runs/cooperative_mappo_v1/smoke_4tls/cooperative_mappo_ep1.pt \
  --diagnostics-output algorithms/mappo/runs/cooperative_mappo_v1/smoke_4tls/training_diagnostics.json
```

Verify a non-empty checkpoint, finite losses, exact complete joint groups of four, `joint_reuse=4`, zero partial groups, zero dropped pending, and policy generation increment only after a complete worker result.

- [ ] **Step 5: Run 20-TLS synchronized smoke**

Run:

```bash
python3 -m algorithms.mappo.train \
  --model-version cooperative_joint_v1 \
  --reward-scope shared_team \
  --critic-scope global \
  --intersections 20 \
  --episodes 8 \
  --workers 8 \
  --duration 120 \
  --base-seed 95211 \
  --checkpoint-every 8 \
  --save algorithms/mappo/runs/cooperative_mappo_v1/smoke_20tls_8w/cooperative_mappo_ep8.pt \
  --diagnostics-output algorithms/mappo/runs/cooperative_mappo_v1/smoke_20tls_8w/training_diagnostics.json
```

Verify each worker produces exactly complete 20-agent joint groups, `joint_reuse=20`, identical team reward per group, zero partial groups, zero dropped pending, and one central update only after all eight workers succeed.

- [ ] **Step 6: Inspect checkpoint recovery**

Load the 20-TLS smoke checkpoint into fresh policy/trainer objects and assert model, both optimizer states, episode, policy generation, objective schemas, training seed range, and RNG restoration match the saved payload.

- [ ] **Step 7: Report and stop**

Write `algorithms/mappo/runs/cooperative_mappo_v1/SMOKE_REPORT.md` containing commands, seeds, durations, worker counts, wall time, throughput, joint invariants, loss diagnostics, and any N/A evaluation fields. Do not start the 2×2 paired short training or any long training until these results are reported to the user.

---

## Plan self-review

- Spec coverage: objective labels, team reward, Actor isolation, Critic semantics/parity, joint alignment, GAE/bootstrap, worker generation, checkpoint recovery, legacy preservation, regressions, and bounded smokes each have an owning task.
- Type consistency: `reward_scope`, `critic_target_scope`, `JointTransition`, `TeamRewardResult`, `joint_step_index`, and algorithm labels use one spelling throughout.
- Scope: no Actor/reward-weight/PPO/SUMO changes and no long training.
- Commit policy: every task explicitly records evidence without staging or committing.
