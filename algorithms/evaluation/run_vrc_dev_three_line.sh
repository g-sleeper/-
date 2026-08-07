#!/usr/bin/env bash
# Three-line dev evaluation for Step B-v3 (D-2026-08-07-06/07).
# VRC Full / NoCollab: dt5-env + phase-collab-scope local + probes.
# senior: frozen pinned ref (same command as preregistration table).
# Only dev seeds 66501-66508; final seeds 77501-77510 are forbidden.
set -euo pipefail
REPO=/home/kemove/devdata1/gsb/citypulse-v2x-sim
PY=/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python
CKPT=${1:-$REPO/algorithms/coslight/runs/vrc/step_b_v3/final.pt}
OUT=$REPO/algorithms/evaluation/runs/vrc_m0_dev
export COSLIGHT_JOINT_DECISION_INTERVAL=10.0
ulimit -n 1048576
cd "$REPO"

echo "[three-line] Step B-v3 full eval (dt5, local scope)"
"$PY" -m algorithms.coslight.evaluate --methods model --checkpoint "$CKPT" \
  --seed 66500 --episodes 8 --workers 8 --duration 300 --intersections 20 --period off_peak \
  --top-k 5 --step-length 0.1 --ai-frame-interval 1.0 \
  --vrc-mode real --phase-collab-scope local \
  --v2x-penetration 0.6 --v2x-paired-seeds --v2x-default-latency-ms 100 --v2x-latency-jitter-ms 50 \
  --v2x-drop-rate 0.05 --v2x-interval-s 5.0 --vrc-ttl-s 10 \
  --vrc-probe-log "$OUT/probe_step_b_v3_full_dt10" \
  --output "$OUT/raw_vrc_step_b_v3_full_dt10.json"

echo "[three-line] Step B-v3 nocollab eval (dt5, local scope)"
"$PY" -m algorithms.coslight.evaluate --methods model --checkpoint "$CKPT" \
  --seed 66500 --episodes 8 --workers 8 --duration 300 --intersections 20 --period off_peak \
  --top-k 5 --step-length 0.1 --ai-frame-interval 1.0 \
  --vrc-mode nocollab --phase-collab-scope local \
  --v2x-penetration 0.6 --v2x-paired-seeds --v2x-default-latency-ms 100 --v2x-latency-jitter-ms 50 \
  --v2x-drop-rate 0.05 --v2x-interval-s 5.0 --vrc-ttl-s 10 \
  --vrc-probe-log "$OUT/probe_step_b_v3_nocollab_dt10" \
  --output "$OUT/raw_vrc_step_b_v3_nocollab_dt10.json"

echo "[three-line] senior anchor eval (frozen pinned ref)"
"$PY" -m algorithms.maxpressure_benchmark.evaluate --methods senior \
  --seeds 66501 66502 66503 66504 66505 66506 66507 66508 \
  --workers 8 --duration 300 --intersections 20 --period off_peak --step-length 0.1 \
  --output "$OUT/raw_senior_v5_dt10.json"

echo "[three-line] done"
