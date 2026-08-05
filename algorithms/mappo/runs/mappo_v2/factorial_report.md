# MAPPO-v2 factorial hard-stop report

Decision: `freeze-to-ippo-v8-ep160`. Full training authorized: `false`.

## Gate reasons

- fewer than two lineages have both higher throughput and lower completed-trip waiting for R-G versus R-L
- R-G throughput is not higher in at least two lineages
- throughput hierarchical CI lower bound is not above zero
- R-G completed-trip waiting is not lower in at least two lineages
- waiting hierarchical CI upper bound is not below zero
- completion rate is lower in too many lineages
- completion-rate hierarchical CI lower bound is below zero
- all-traffic waiting worsens in too many lineages
- all-traffic waiting hierarchical CI upper bound is above zero
- all-traffic timeLoss worsens in too many lineages
- all-traffic timeLoss hierarchical CI upper bound is above zero

## Three-layer attribution

1. Reward-setting gap: Yu et al. evaluate MAPPO/IPPO in common-reward cooperative tasks; CityPulse v5a instead trains each intersection against its local reward, so global context only predicts local returns and does not create a shared network-level objective.
2. Shared-Actor cancellation: gradient cosine 0.9993, probability-response cosine 0.999989, selected-action sign disagreements 1/3200.
3. Joint-state diversity: expected ceiling 160; exact per-cell batch counts are in JSON.
