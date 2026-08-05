# MAPPO-v1.1-AS bounded smoke report

Date: 2026-08-04 (Asia/Shanghai)

## Scope

This is an execution-chain smoke only. It does not support a traffic-quality
or convergence claim. The policy was randomly initialized and trained for one
4-intersection, 120-second episode with one sampling worker.

## Verification before smoke

- `python3 -m pytest algorithms/mappo algorithms/ippo/test_controller.py algorithms/evaluation/test_evaluation.py -q`
- Result: `393 passed in 3.59s`.
- `python3 -m compileall -q algorithms/mappo`
- Result: exit code 0.

## Command

```bash
python3 -m algorithms.mappo.train \
  --model-version cooperative_joint_owner_conditioned_v1 \
  --reward-scope shared_team \
  --critic-scope global \
  --intersections 4 --episodes 1 --workers 1 --duration 120 \
  --base-seed 95701 --checkpoint-every 1 \
  --save algorithms/mappo/runs/cooperative_mappo_v1_1_as/smoke_4tls_seed95701/cooperative_mappo_v1_1_as_ep1.pt \
  --diagnostics-output algorithms/mappo/runs/cooperative_mappo_v1_1_as/smoke_4tls_seed95701/training_diagnostics.json
```

## Result

- Status: complete; worker success `1/1`; policy generation `0 -> 1`.
- Complete joint states: 8; owner-conditioned Critic inputs: 32; joint reuse: 4.0.
- Dropped pending transitions: 0; rollout value replay max error:
  `1.19e-7`.
- Finite update: actor loss `-0.009884`, Critic loss `0.014311`,
  actor gradient norm `0.051373`, Critic gradient norm `0.303930`.
- Explained variance changed from `-2.5665` to `-1.8494`. This one-update
  value is only a chain-health diagnostic.
- Checkpoint SHA-256:
  `b87da978f64dce6f8d296309663400320b932dc475357d03e9d2731fdeea53ef`.
- Fresh compatibility-checked load recovered model version
  `cooperative_joint_owner_conditioned_v1`, episode 1, generation 1,
  training seed `95701..95701`, worker count 1, duration 120 seconds, and all
  16 policy tensors.

No collision was reported. SUMO did report the pre-existing warning
`Missing green phase in tlLogic '891', program 'demo_19_off_peak' for tl-index 7`.
Per project constraints, no network, route, `tlLogic`, demand, or upstream
control file was changed.

Evaluation metrics are `N/A`; this smoke did not run held-out evaluation.
