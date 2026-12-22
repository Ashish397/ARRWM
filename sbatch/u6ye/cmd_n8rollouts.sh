#!/bin/bash
# Replicate-check rollouts: 8 videos from EACH 8-node replicate checkpoint.
#
# Purpose: the primary arms were trained by joining 8 separate allocations over
# a c10d rendezvous; the _n8 replicates trained inside ONE allocation from the
# same seed and recipe. The panel sampling seed is model- and action-invariant
# (it hashes the context id only), so the same context+action under the same
# objective should give a visually near-identical video. Any real divergence
# points at the launch topology.
#
# MODEL_ID deliberately matches the primary run, so filenames are identical and
# the two folders can be compared file-by-file. Output goes to its own dir.
set -uo pipefail
HERE=${TF_SCRIPTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
unset TF_FBOTS TF_ZARR_ROOT TF_ZARR_SRC TF_MOTION_ROOT TF_CAPTION_ROOT \
      TF_POOL TF_MANIFEST TF_SS_VAE TF_LMDB_OUT TF_TRAIN_OUT TF_CODE TF_ROOT \
      TF_PY TF_CTRL TF_RUN TF_LOG TF_BATCH TF_NSHARDS TF_TRAIN_NODES TF_HF_HOME TF_TORCH_HOME
source "$HERE/tf_env.sh" || { echo "FATAL: cannot source tf_env.sh"; exit 1; }
tf_offline_env

ROOT=$TF_ROOT
RUNTIME=$ROOT/runtime
CODE=$RUNTIME/ARRWM
PORTABLE=$RUNTIME/panel32_portable
OUTBASE=$ROOT/tf_ablation/n8_check
Q=$TF_CTRL/claims_n8
mkdir -p "$Q" "$OUTBASE" "$TF_LOG"

export PYTHONPATH="$RUNTIME/python_packages:$CODE:$CODE/action-forcing"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export EVAL_SPAN_MATCH_TRAINING=1
export WORLD_SIZE=1 RANK=0 LOCAL_RANK=0
unset AF_SNAPSHOT_STEPS AF_EVAL_STEPS

ACTION=${N8_ACTION:-F}
SHARDS=${N8_SHARDS:-8}

worker() {
  local gpu=$1
  while true; do
    local got=""
    for arm in mse kl; do
      for s in $(seq 0 $((SHARDS - 1))); do
        local u="${arm}_${s}"
        [ -e "$Q/$u.done" ] && continue
        [ -d "$Q/$u" ] && continue
        if mkdir "$Q/$u" 2>/dev/null; then got="$u"; break 2; fi
      done
    done
    [ -z "$got" ] && { echo "[gpu$gpu] no units left"; return 0; }
    local arm=${got%_*} s=${got##*_}
    case "$arm" in
      mse) CKPT=$ROOT/tf_ablation/train8/run_tf10k_n8/action_ode_step0000500.pt
           MODEL_ID=ours_mse4rung; OBJ=pointwise_mse ;;
      kl)  CKPT=$ROOT/tf_ablation/train8/run_tfkl10k_n8/action_ode_step0000500.pt
           MODEL_ID=ours_kl4rung;  OBJ=local_kl ;;
    esac
    echo "[gpu$gpu] $got -> $MODEL_ID shard $s action $ACTION"
    CUDA_VISIBLE_DEVICES=$gpu "$TF_PY" "$CODE/grids/eval/ode_panel32_runner.py" \
      --panel-manifest "$CODE/grids/eval/panel32_locked_v3.json" \
      --source-provenance "$PORTABLE/panel32_source_provenance.json" \
      --bundle-index "$PORTABLE/panel32_seed_bundles.json" \
      --checkpoint "$CKPT" \
      --teacher-checkpoint "$RUNTIME/causal_lora_step0005000.pt" \
      --config "$CODE/configs/ar_eval_dmd_student.yaml" \
      --wan-model-root "$RUNTIME" \
      --output "$OUTBASE/$arm" \
      --model-id "$MODEL_ID" \
      --objective "$OBJ" \
      --action "$ACTION" \
      --shard-count 32 --shard-index "$s" \
      >>"$TF_LOG/n8_${got}.log" 2>&1 \
      && touch "$Q/$got.done" \
      || { echo "[gpu$gpu] $got FAILED"; touch "$Q/$got.fail"; }
  done
}

PIDS=()
for g in $(seq 0 $((TF_GPUS_PER_NODE - 1))); do worker "$g" & PIDS+=($!); done
RC=0; for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
echo "N8 ROLLOUTS PASS COMPLETE on $(hostname) rc=$RC"
exit $RC
