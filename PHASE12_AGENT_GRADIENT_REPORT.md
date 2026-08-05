# Phase 12 per-agent Actor-gradient report

## Question

Phase 11 showed that Local and Global Critics disagree on roughly 25% of advantage signs while producing almost the same shared-Actor gradient. Phase 12 asks whether global advantage normalization hides useful intersection-specific MAPPO signals, and whether per-agent normalization is promising enough to justify a separately named MAPPO-v2 short training run.

This is a frozen-policy, first-step diagnostic. It uses the score-function term only and intentionally excludes entropy and later PPO clipping/minibatch effects. No parameter gradient is accumulated, no optimizer is called, and no checkpoint is changed.

## Implementation and verification

- Decomposes the direct Actor gradient into one contribution per intersection using the same Actor forward graph.
- Verifies that the sum of per-intersection contributions reconstructs the direct gradient.
- Compares three counterfactual weight modes on the same transitions: current global normalization, per-agent normalization, and no normalization.
- Preserves N/A for zero-gradient comparisons. `demo_13` has one candidate action, so its categorical log-probability and Actor gradient are exactly zero by construction.
- Review added explicit `intersection_id` fields and an exact definition stating that the probe excludes entropy and PPO clipping.
- Final focused tests passed; full repository regression passed with 309 tests and 703 subtests; compileall passed.

## Runtime

- Source Actor: Global-Critic episode-32 checkpoint.
- Comparison Critics: paired Local/Global episode-32 checkpoints.
- Seeds: 63101-63108, held out from training.
- Network: all 20 controlled intersections.
- Duration: 300 seconds, off-peak.
- Workers: 8, one low-priority group pinned to CPU 20-31.
- Transitions: 3,200 execution-aligned transitions.
- Worker failures: 0.
- Maximum Actor log-probability replay error: `2.384185791015625e-7`.

The Phase 11 aggregate result reproduced exactly: advantage correlation `0.882314`, sign disagreement `24.9688%`, and current-gradient cosine `0.999302`.

## Normalization results

| Mode | Local/Global gradient cosine | Local/Global gradient norm | Local/Global coherence | Local/Global mean pairwise agent cosine | Reconstruction max error |
|---|---:|---:|---:|---:|---:|
| Global normalization | 0.999302 | 0.063456 / 0.065452 | 0.732834 / 0.710323 | 0.155275 / 0.149224 | 3.26e-8 |
| Per-agent normalization | 0.998108 | 0.043660 / 0.046167 | 0.605060 / 0.564391 | 0.242142 / 0.161509 | 1.58e-8 |
| No normalization | 0.999392 | 0.008030 / 0.006290 | 0.766104 / 0.728241 | 0.194051 / 0.129706 | 3.73e-9 |

Per-agent normalization changes the Local gradient relative to its current version with cosine `0.991928` and the Global gradient with cosine `0.995110`. However, Local versus Global cosine only falls by `0.001194`, from `0.999302` to `0.998108`. The centralized Critic still does not produce a materially distinct aggregate policy direction.

## Intersection contribution findings

Under current global normalization, `demo_11` (`agent 10`) supplies 46.05% of the sum of Local contribution norms and 45.22% of Global. Per-agent normalization reduces those shares to 12.90% and 14.35%, so it does achieve its balancing objective.

The newly balanced gradients are more heterogeneous:

- `demo_10` Local/Global per-agent gradient cosine becomes `-0.9312`;
- `demo_3` becomes `-0.4757`;
- `demo_2` becomes `0.0902`;
- five Local and five Global intersection contributions point against their own final aggregate gradient.

Despite these local disagreements, the weighted aggregate direction remains almost unchanged. The coherence ratio drops from `0.7328/0.7103` to `0.6051/0.5644`, which means per-agent normalization increases magnitude-weighted cancellation rather than turning the disagreements into a stronger coherent MAPPO update.

## Decision

Do not start a per-agent-normalization MAPPO-v2 training run based on this result. It would change PPO behavior but the counterfactual first-step gradient remains almost collinear between Local and Global Critics, while cross-intersection cancellation becomes worse. Training it now would spend compute on a weak hypothesis.

The next useful read-only diagnostic is action-conditioned advantage covariance: for each intersection and candidate phase, measure how Local and Global advantages correlate with the Actor score and whether the centralized Critic changes relative action preference rather than only baseline level/scale. If that also collapses, the next meaningful experiment is a one-factor Critic architecture ablation, such as topology-aware/attention aggregation, not more vanilla MAPPO-v1 epochs.

Known upstream TLS 891 missing-green and emergency-braking warnings recurred. No SUMO network, route, tlLogic, demand, or upstream controller file was changed.
