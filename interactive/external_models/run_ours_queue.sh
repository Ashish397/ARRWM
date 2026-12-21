#!/usr/bin/env bash
# 30 s fleets (32 E1 windows x 9 commands) for OUR arms, queued behind the external fleets:
#   2. ODE arms rollkl10k@400 + roll10k@400: E1 recorder, 40 chunks, clean-fill  -> experiments/e1/rec/long40
#   3. decode those recordings to mp4                                            -> rec/long40/.motion_check/<arm>/
#   4. DMD rolling arms no_commit@1000, no_aux@1000, no_gan@1000            -> logs/eval_final/ours30s/<tag>/
# Every step skips existing outputs; a failed step is retried once. Detached with setsid.
set -u
ROOT=/home/ashish/ARRWM; cd "$ROOT"
PY=$HOME/miniconda3/envs/flash/bin/python
LOG=$ROOT/logs/ours30s; OUT=$ROOT/logs/eval_final/ours30s; mkdir -p "$LOG" "$OUT"
export PYTHONPATH=$ROOT:$ROOT/action-forcing PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[ours-queue] $* $(date)" >> "$LOG/queue.log"; }
gpu_idle() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')" ]; }
wait_idle() { local i=0; while [ $i -lt 60 ]; do if gpu_idle; then i=$((i+5)); else i=0; fi; sleep 5; done; }
step() { local label=$1; shift; for attempt in 1 2; do wait_idle; say "START $label (attempt $attempt)"; ( time "$@" ) > "$LOG/$label.log" 2>&1; rc=$?; say "END $label exit=$rc"; [ $rc -eq 0 ] && return 0; sleep 60; done; return 1; }
ckpt() { awk -v k="$1" '$1==k{print $2}' "$LOG/ckpts.txt"; }
# 0. wait for the external fleets (Matrix-Game 2 is the last one)
say "waiting for external fleets"
until [ "$(ls $ROOT/logs/eval_final/fleet30s/matrixgame2/matrixgame_*.mp4 2>/dev/null | wc -l)" -ge 288 ] || grep -q 'ALL DONE' $ROOT/logs/fleet30s/queue.log; do sleep 120; done
say "external fleets done"
DMD_OK=1   # smoke/sign check removed at user request
# 2. ODE arms: recorder, one process per window
ode_record() {
  for pair in u31:0 u37:1 u48:2 u00:3 u04:4 u01:5 a00:7 a19:8 a20:9 n05:10 n12:11 n14:12 m30:13 m32:14 m33:15 m36:16 m38:17 m42:18 m45:19 m83:20 m89:21 m93:22 m103:23 m111:24 m128:25 b00:26 b01:27 b02:28 b36:33 b40:34 b102:40 b103:41; do
    uid=${pair%%:*}; w=${pair##*:}
    if [ "$(ls -d experiments/e1/rec/long40/flow_kl4rung_cf/${uid}_*_s0 experiments/e1/rec/long40/flow_mse4rung_cf/${uid}_*_s0 2>/dev/null | wc -l)" -ge 18 ] && \
       [ "$(ls experiments/e1/rec/long40/flow_kl4rung_cf/${uid}_*_s0/steps.npz experiments/e1/rec/long40/flow_mse4rung_cf/${uid}_*_s0/steps.npz 2>/dev/null | wc -l)" -ge 18 ]; then echo "[rw] $uid complete"; continue; fi
    RW_WINDOW=$w RW_WINDOW_JSON=experiments/e1/scene_shortlist/accepted_windows.json RW_OUT=experiments/e1/rec/long40 \
      RW_CLEAN_FILL=1 RW_ARMS=mse4rung,kl4rung RW_CHUNKS=40 $PY experiments/e1/record_window.py || return 1
  done
}
step ode_record ode_record
step ode_decode $PY experiments/e1/decode_long40.py
# 4. DMD arms through the engine (lean checkpoints are picked up automatically)
if [ "$DMD_OK" = 1 ]; then
  for arm in no_commit no_aux no_gan; do
    step dmd_$arm $PY interactive/external_models/ours_fleet_30s.py --ckpt "$(ckpt $arm)" --tag $arm --out "$OUT/$arm"
  done
fi
say "ALL DONE"
