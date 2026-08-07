#!/usr/bin/env bash
# Three-line dev evaluation for Step B-v4 (D-2026-08-07-08, collab gate on).
# VRC Full / NoCollab: dt10-env + phase-collab-scope local + collab gate + probes.
# senior: frozen pinned ref from step_b_v3 run (raw_senior_v5_dt10.json).
# Only dev seeds 66501-66508; final seeds 77501-77510 are forbidden.
set -euo pipefail
REPO=/home/kemove/devdata1/gsb/citypulse-v2x-sim
PY=/home/kemove/anaconda3/envs/v2x-ai-py310/bin/python
CKPT=${1:-$REPO/algorithms/coslight/runs/vrc/step_b_v4/final.pt}
OUT=$REPO/algorithms/evaluation/runs/vrc_m0_dev
export COSLIGHT_JOINT_DECISION_INTERVAL=10.0
ulimit -n 1048576
cd "$REPO"

echo "[three-line] Step B-v4 full eval (dt10, local scope, gate on)"
"$PY" -m algorithms.coslight.evaluate --methods model --checkpoint "$CKPT" \
  --seed 66500 --episodes 8 --workers 8 --duration 300 --intersections 20 --period off_peak \
  --top-k 5 --step-length 0.1 --ai-frame-interval 1.0 \
  --vrc-mode real --phase-collab-scope local --collab-gate on \
  --v2x-penetration 0.6 --v2x-paired-seeds --v2x-default-latency-ms 100 --v2x-latency-jitter-ms 50 \
  --v2x-drop-rate 0.05 --v2x-interval-s 5.0 --vrc-ttl-s 10 \
  --vrc-probe-log "$OUT/probe_step_b_v4_full_dt10" \
  --output "$OUT/raw_vrc_step_b_v4_full_dt10.json"

echo "[three-line] Step B-v4 nocollab eval (dt10, local scope, gate on)"
"$PY" -m algorithms.coslight.evaluate --methods model --checkpoint "$CKPT" \
  --seed 66500 --episodes 8 --workers 8 --duration 300 --intersections 20 --period off_peak \
  --top-k 5 --step-length 0.1 --ai-frame-interval 1.0 \
  --vrc-mode nocollab --phase-collab-scope local --collab-gate on \
  --v2x-penetration 0.6 --v2x-paired-seeds --v2x-default-latency-ms 100 --v2x-latency-jitter-ms 50 \
  --v2x-drop-rate 0.05 --v2x-interval-s 5.0 --vrc-ttl-s 10 \
  --vrc-probe-log "$OUT/probe_step_b_v4_nocollab_dt10" \
  --output "$OUT/raw_vrc_step_b_v4_nocollab_dt10.json"

echo "[three-line] senior anchor: reuse frozen $OUT/raw_senior_v5_dt10.json"
test -f "$OUT/raw_senior_v5_dt10.json" || {
  echo "senior anchor missing; run the senior eval command from run_vrc_dev_three_line.sh" >&2
  exit 1
}

echo "[three-line] done"
