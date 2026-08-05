# Cooperative MAPPO-v1 bounded smoke report

Date: 2026-08-04 (Asia/Shanghai)  
Worktree: `/home/kemove/devdata1/gsb/citypulse-v2x-sim-mappo`  
Branch: `codex/mappo-v1`  
Training purpose: execution-chain health only; not an effectiveness experiment

## Frozen objective

- Model: `cooperative_joint_v1`
- Algorithm label: `cooperative_mappo`
- Reward scope: `shared_team`
- Team reward: mean of all configured intersections' v5a raw rewards, then one clip to `[-3, 1]`
- Critic target: one owner-independent `team_return` per synchronized joint step
- Actor: unchanged decentralized IPPO-v8 local Actor
- Actor/Critic init seeds: 42 / 43
- Period: `off_peak`
- Episode duration: 120 s
- No IPPO initialization or transfer weights

## Commands

```bash
python3 -m algorithms.mappo.train \
  --model-version cooperative_joint_v1 \
  --reward-scope shared_team \
  --critic-scope global \
  --intersections 4 --episodes 1 --workers 1 --duration 120 \
  --base-seed 95201 --checkpoint-every 1 \
  --save algorithms/mappo/runs/cooperative_mappo_v1/smoke_4tls/cooperative_mappo_ep1.pt \
  --diagnostics-output algorithms/mappo/runs/cooperative_mappo_v1/smoke_4tls/training_diagnostics.json

python3 -m algorithms.mappo.train \
  --model-version cooperative_joint_v1 \
  --reward-scope shared_team \
  --critic-scope global \
  --intersections 20 --episodes 8 --workers 8 --duration 120 \
  --base-seed 95211 --checkpoint-every 8 \
  --save algorithms/mappo/runs/cooperative_mappo_v1/smoke_20tls_8w/cooperative_mappo_ep8.pt \
  --diagnostics-output algorithms/mappo/runs/cooperative_mappo_v1/smoke_20tls_8w/training_diagnostics.json
```

## Results

| Check | 4 TLS / 1 worker | 20 TLS / 8 workers |
|---|---:|---:|
| Training seeds | 95201 | 95211–95218 |
| Complete workers | 1 / 1 | 8 / 8 |
| Wall time | 49.3 s | 71.2 s |
| Completed episodes | 1 | 8 |
| Synchronized joint windows | 8 | 64 |
| Actor samples after broadcast | 32 | 1,280 |
| Joint-state reuse | 4.00 | 20.00 |
| Unique global Critic inputs | 8 | 64 |
| Partial joint groups | 0 | 0 |
| Dropped pending joint actions | 0 | 0 |
| Sampled generation → updated generation | 0 → 1 | 0 → 1 |
| Actor loss | -0.009985 | -0.008951 |
| Critic loss | 0.002699 | 0.002605 |
| Entropy | 0.967798 | 0.887926 |
| Approx. KL | 0.000689 | -0.000238 |
| Clip fraction | 0.0 | 0.0 |
| Actor / Critic grad norm | 0.077814 / 0.051068 | 0.039261 / 0.059160 |
| Value replay max abs. error | 7.5e-8 | 1.49e-7 |
| EV pre → post | -452.93 → -265.97 | -24.41 → -0.97 |
| Team reward mean | 0.001020 | -0.003526 |
| Finite diagnostics | yes | yes |

The 20-TLS batch produced exactly 64 owner-independent global Critic inputs for 64 joint windows and 1,280 Actor samples after 20-agent broadcast. This is the expected cooperative MAPPO batch geometry. Any missing intersection, incomplete worker set, schema mismatch, generation mismatch, requested/applied mismatch, or nonzero shared-team `dropped_pending` would have rejected the whole batch before optimizer update.

The very negative explained variance in these one-update smokes is not an effectiveness result. The only supported conclusion is that the update is finite, the value target/replay path is consistent, and the 20-TLS run improved this tiny batch's EV from -24.41 to -0.97. More training cannot be inferred to be beneficial from these numbers alone.

## Checkpoints and recovery

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `smoke_4tls/cooperative_mappo_ep1.pt` | 1,206,746 | `ebfe69fd8f5038de3963c4f680b019358af1ff059a0e1cc73e610e88aeaf9140` |
| `smoke_20tls_8w/cooperative_mappo_ep8.pt` | 1,256,154 | `0e253c8c748e8e8b43533ed2343e926fb3d715b5c179ca1d2f269b485e624e9e` |

Each final checkpoint is byte-identical to its final periodic checkpoint. The 20-TLS file was loaded into fresh policy/trainer objects and verified against the saved payload for:

- all 16 policy tensors;
- Actor and Critic optimizer state;
- Python, NumPy, Torch CPU and both CUDA RNG states;
- format version 2, cooperative objective schemas, episode 8 and generation 1;
- training seeds 95211–95218, 8 workers and 120 s duration.

The recovery test exposed a PyTorch lazy-CUDA initialization ordering edge case: a queued `manual_seed_all()` could overwrite a subsequently queued checkpoint RNG state. A regression test was added and restoration now initializes CUDA before applying the saved CUDA RNG states. The real smoke checkpoint then passed complete restoration.

## Verification and observed upstream warnings

- Final regression: `378 passed in 8.13s` for `algorithms/ippo algorithms/evaluation algorithms/mappo`.
- Independent final review: no High/Medium findings; checkpoint-focused suite `30 passed`.
- `python3 -m compileall -q algorithms/mappo`: exit 0.
- Repeated upstream warning: TLS 891 / `demo_19_off_peak` lacks green phase for tl-index 7.
- SUMO also emitted a small number of emergency-braking warnings during random-policy smoke.
- No SUMO network, routes, tlLogic, traffic demand, vehicle model or upstream controller was modified.
- An unrelated CoLight evaluation worker (`seed=9964`) from `/home/kemove/devdata1/gsb/citypulse-v2x-sim` restarted and overlapped part of the 20-TLS smoke. Its SUMO session, port, worktree and outputs were isolated from MAPPO, so no rollout data were mixed; however, the reported 71.2 s wall time and derived throughput are not a clean resource-isolated performance benchmark.

CUDA RNG was verified on the same two-GPU server topology used to create the checkpoint. Strict CUDA RNG reproducibility across machines with a different GPU count is not claimed; CPU-only restore safely skips the CUDA portion, and evaluation with `restore_rng=False` does not initialize CUDA.

## Evaluation fields

Formal travel time, waiting time, queue, throughput, decision latency, fuel intensity, confidence intervals, and IPPO/MAPPO paired deltas are all **N/A**. These runs used training seeds and were not held-out deterministic evaluations.

Per the implementation plan, stop here. Do not start 2×2 paired short training or any long training until this smoke report has been reviewed with the user.
