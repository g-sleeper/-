# MAPPO Phase 13: Action-conditioned advantage / Actor-score covariance

## Decision

The centralized Critic does create action-conditioned and intersection-level
credit differences, but the shared Actor still aggregates them into almost the
same batch update as the Local Critic. This supports the hypothesis that the
current bottleneck is shared-policy credit aggregation rather than missing
centralized information.

Do not extend vanilla MAPPO-v1 training to episode 64/full scale from this
result. Do not train the previously considered per-agent-normalization variant:
Phase 12 already showed that it reduces coherence without materially separating
the Local/Global update. The next safe gate is a read-only one-step policy
response/Jacobian probe, followed—only if it shows a useful behavioral
separation—by a separately named, paired MAPPO-v2 Actor-factor experiment.

## Frozen contract

- Actor inputs and inference remain local-only.
- Actor architecture, candidate phase semantics, ETA buckets, action mask,
  reward, 15-second decision period, PPO settings and evaluation seeds are
  unchanged.
- The probe uses `torch.autograd.grad` only. It does not accumulate `.grad`,
  call an optimizer, update a policy generation or write a checkpoint.
- The sampled actions are execution-aligned transitions from one complete
  eight-worker, single-generation batch.
- Missing and zero-norm quantities remain `N/A` (`null`), not zero.

## Exact diagnostic

For each observed `(intersection, selected candidate)` group, under the same
global advantage normalization used by the trainer, the first-step Actor loss
gradient is decomposed as

```text
g_group(w) = gradient[-sum(log pi(a|o) * w) / N]
           = mean(w_group) * gradient[-sum(log pi(a|o)) / N]
             + within-action covariance component.
```

The calculation excludes entropy and PPO clipping. At the first replay step the
old/new policy ratio is one, so clipping is inactive; this probe does not model
later shuffled minibatches or PPO epochs. Conditional action means are
observational policy-gradient diagnostics, not causal estimates of changing a
phase, because selected actions co-vary with state and action availability.

## Verification

- RED: the focused test failed with the expected missing
  `action_score_covariance` field.
- GREEN fixture: each candidate has at least two distinct state/reward samples,
  producing non-zero within-action covariance while preserving Actor weights.
- Focused diagnostic tests: 6 passed.
- Full repository regression: 309 passed and 703 subtests passed.
- `compileall` passed.
- gstack checklist review: no critical issue; per-agent weighted/covariance
  norms and a second exact-reconstruction assertion were added before the final
  regression.

## Full-network probe

- Actor: Global-Critic episode-32 Actor, frozen.
- Critics: paired Local-Critic and Global-Critic episode-32 checkpoints.
- Network: all 20 controlled intersections.
- Seeds: 63101–63108; off-peak; 300 seconds; 8 parallel workers.
- Samples: 3,200 aligned transitions, 160 per intersection.
- Observed action groups: all 52 candidates; every phase mapping is present.
- Smallest/largest action group: 34/160 samples.
- Worker failures: none.

Raw artifact:
`phase13_diagnostics/phase13_action_score_covariance_global_actor_ep32_seed63101_63108.json`.

## Aggregate result

| Actor loss-gradient component | Local norm | Global norm | Local/Global cosine | Local/Global delta norm |
|---|---:|---:|---:|---:|
| Complete weighted gradient | 0.063456 | 0.065452 | 0.999302 | 0.003128 |
| Action-conditional mean component | 0.026844 | 0.025759 | 0.991348 | 0.003625 |
| Within-action covariance component | 0.037158 | 0.040179 | 0.993145 | 0.005440 |

The covariance component is not negligible: its norm is 58.56% of the Local
complete-gradient norm and 61.39% of the Global norm. Nevertheless, the mean
and covariance differences partially cancel when recombined, making the final
Local/Global gradient more aligned than either component.

Numerical integrity:

- Sum of 52 action-group gradients versus the existing direct gradient:
  maximum absolute error `3.446e-8`.
- Conditional-mean plus covariance reconstruction: maximum absolute error
  `1.397e-9`.
- Frozen-Actor rollout log-probability replay error remains `2.384e-7`.

## Intersection/action result

- Among 19 intersections with more than one candidate, Local and Global choose
  the same highest conditional-mean candidate for 12 and disagree for 7
  (36.84%). `demo_13` has one candidate and remains `N/A` for direction/correlation.
- Across all 50 within-intersection candidate pairs, 13 preference contrasts
  have different signs (26%).
- The complete per-intersection Local/Global gradient is opposite for
  `demo_5` and `demo_6`.
- The within-action covariance gradient is opposite for `demo_2`, `demo_3`
  and `demo_10`.

| Intersection | Local best candidate/phase | Global best candidate/phase |
|---|---:|---:|
| demo_1 | 3 / 4 | 0 / 1 |
| demo_2 | 0 / 1 | 1 / 2 |
| demo_5 | 0 / 1 | 1 / 2 |
| demo_6 | 1 / 2 | 2 / 3 |
| demo_7 | 0 / 1 | 1 / 2 |
| demo_12 | 0 / 1 | 3 / 4 |
| demo_18 | 0 / 1 | 1 / 2 |

The mismatch is strongly magnitude-imbalanced. `demo_11` alone contributes
46.05%/45.22% of the summed Local/Global per-intersection complete-gradient
norms and 35.79%/33.80% of the covariance norms. Several intersections with
the sharpest Local/Global disagreement contribute much less to the shared
aggregate.

## Interpretation and next gate

1. The Global Critic is not merely fitting returns differently: it changes
   candidate-conditioned weights and sometimes reverses per-intersection
   gradient directions.
2. Vanilla MAPPO-v1's shared Actor largely suppresses those differences through
   cross-intersection magnitude imbalance and cancellation. This explains how
   Critic explained variance can improve without yielding a materially new net
   Actor update or better held-out traffic control.
3. Action-conditional mean rankings are diagnostic, not causal action values;
   they cannot by themselves select a new reward or phase policy.
4. The next read-only test should apply matched infinitesimal Local/Global
   aggregate gradients to cloned Actors and measure per-intersection candidate
   probability/KL changes on the same observations. If those behavioral changes
   are also nearly identical, a future MAPPO-v2 should test exactly one Actor
   sharing factor (for example an intersection-conditioned decentralized head)
   against a Local-Critic control with the identical Actor change. Vanilla
   MAPPO-v1 remains the untouched baseline.

## Operational notes

The server remained occupied by two unrelated RF-DETR jobs, so only one
low-priority eight-worker probe was run on CPU 20–31; no 8+8 run or training was
started. The known TLS 891 missing-green and SUMO emergency-braking warnings
recurred and were only recorded. No network, route, tlLogic, demand or upstream
controller file was changed. No Git commit, push or upload was performed.
