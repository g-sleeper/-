# MAPPO-v1 implementation plan

## Goal

Implement and verify the first MAPPO baseline for CityPulse using CTDE while preserving the verified IPPO v8 actor, local observation, action semantics, reward, execution timing, PPO hyperparameters, sampling model, and evaluation contract.

## Non-negotiable constraints

- Actor execution uses local intersection inputs only.
- Critic training may use the ordered global state for all controlled intersections.
- Vanilla MAPPO and the paired local-critic baseline start from random initialization.
- Workers collect only; one central learner updates a complete single-generation batch.
- Invalid or incomplete workers invalidate the whole on-policy batch.
- Requested actions must be verified against the eventual applied green phase before a transition is trainable.
- Terminal and time-limit truncation remain distinct.
- No SUMO network, route, tlLogic, demand, or upstream controller changes.
- No long training, commit, or push without explicit user approval.

## Phases

| Phase | Scope | Status | Exit criteria |
|---|---|---|---|
| 0 | Site inspection, design, isolated worktree | complete | Clean `codex/mappo-v1` worktree at `e5d6f7c`; design approved |
| 1 | Static contracts: config, centralized state, Actor/Critic | complete | 92 MAPPO static/IPPO regression tests pass; Actor isolation and paired initialization verified |
| 2 | Rollout contracts: applied action, GAE, termination | complete | 112 full regression tests pass; transition alignment and bootstrap semantics verified |
| 3 | Learner and generation-safe batch validation | complete | 126 full regression tests pass; invalid batches cannot update or advance generation |
| 4 | Atomic checkpoint/resume | complete | 132 full regression tests pass; model, optimizers, RNG and metadata restore exactly |
| 5 | Protocol/parallel integration and paired evaluator | complete | Full IPPO/evaluation/MAPPO suite: 159 passed; seed isolation and periodic checkpoint review fixes verified |
| 6 | Four-intersection smoke | complete | 4 workers, 4 episodes, 120 s; 128 transitions, one central update, generation 0→1, no invalid/pending drops |
| 7 | Review and short-pair readiness report | complete | Correctness findings fixed; fail-fast cancellation retained as a pre-long-train efficiency item; no long training started |
| 8 | 20-TLS paired 16-episode short training | complete | Both groups completed 4 generations/6400 transitions with zero pending drops; checkpoints restored; global Critic EV exceeded local in all four batches; no training extension started |
| 9 | Deterministic checkpoint evaluation and paired six-metric report | complete | Pure decentralized model inference verified; 4-TLS smoke and 20-TLS 8-seed paired official evaluation complete; no missing metrics; short MAPPO checkpoint did not beat local control |
| 10 | Medium paired continuation to ep32 | complete | Both reached episode 32/generation 8 with complete checkpoints; 16/16 held-out sessions completed; MAPPO gap narrowed but throughput/waiting still trail local and both methods degraded from ep16 |
| 11 | Checkpoint-curve and reward-alignment diagnosis | complete | 80-session curve plus action-service, two frozen-Actor same-rollout Critic probes and reward accounting complete; 309 tests and 703 subtests pass; no ep64/full training justified |
| 12 | Per-agent Actor-gradient decomposition | complete | One 8-worker, 3,200-transition full-network probe shows per-agent normalization reduces demo_11 dominance but Local/Global gradient cosine remains 0.998108 and coherence worsens; no MAPPO-v2 training justified |
| 13 | Action-conditioned advantage / Actor-score covariance | complete | All 52 action groups exactly reconstruct the frozen-Actor gradient; 7/19 multi-action intersections reverse best-candidate ranking, but covariance cosine remains 0.993145 and the pooled gradient returns to 0.999302 |

## Implementation decisions

- Central critic schema: `centralized_local_obs_pool_v1`.
- Critic: shared local encoder, masked mean global pool, agent-conditioned value head.
- Local-critic comparison is exposed through the same implementation path using `critic_scope=local|global`.
- The local observation and candidate phase feature formulas must be golden-tested against IPPO v8 before runtime use.
- Phase 1 does not refactor IPPO into a common library.
- Missing controlled intersections are fatal for a training rollout; masks support padding/tests rather than silent protocol loss.

## Verification commands

- `python3 -m pytest algorithms/ippo/test_controller.py algorithms/evaluation/test_evaluation.py -q`
- `python3 -m pytest algorithms/mappo -q`
- Narrow phase-specific tests before the combined suite.

## Errors encountered

| Error | Attempt | Resolution |
|---|---|---|
| SSH blocked by local sandbox during worktree creation | 1 | Re-ran approved `ssh` command with escalation; worktree created successfully |
| Remote host has no `apply_patch` executable | 1 | Create edits locally with `apply_patch`, then sync the resulting files to the isolated remote worktree |
| Isolated worktree lacked Git-ignored generated SUMO manifests/network/signals | 1 | First smoke failed before simulation/update; copied the exact ignored runtime assets from the verified IPPO worktree and verified key SHA-256 values before retrying |

## Superpowers plan

- Installed Superpowers 6.2.0 with user approval.
- Detailed executable plan: `docs/superpowers/plans/2026-08-01-mappo-v1.md`.
- Execution mode: inline `superpowers:executing-plans`; tasks are tightly coupled through one remote Protocol/runtime state machine.
- Test discipline: `superpowers:test-driven-development`; no production source is written before the associated test is observed failing for the expected missing behavior.

## Scope boundary for this development turn

The approved ep32 continuation and evaluation are complete. Do not extend to ep64/200 or full training. The next proposed gate is read-only/intermediate-checkpoint diagnosis because both methods' throughput/waiting degraded from ep16.

The approved Phase 11 diagnosis is complete. The full ep16-32 checkpoint curve
provides no basis for ep64/full training. Frozen-Actor probes show roughly 25%
advantage-sign disagreement but aggregate Local/Global Actor-gradient cosine
above 0.9993. The next proposed gate is read-only per-agent gradient and
normalization analysis; any update-rule change must be a separately named,
one-factor MAPPO-v2 ablation.

Phase 12 completed that read-only gate. Per-agent normalization lowers the
Local/Global gradient cosine only from 0.999302 to 0.998108 while reducing
coherence, so a per-agent-normalization training ablation is not approved by
the evidence. The next proposed gate is action-conditioned advantage/Actor-score
covariance, still read-only.

Phase 13 completed the action-conditioned gate. Centralized credit reverses
some per-intersection candidate preferences, but shared-Actor aggregation makes
the complete update almost identical. No ep64/full training is approved. The
next proposed gate is a read-only one-step policy-response/Jacobian probe before
considering a separately named one-factor Actor-sharing MAPPO-v2 experiment.
