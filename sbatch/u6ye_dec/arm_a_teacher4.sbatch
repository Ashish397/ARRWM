#!/bin/bash
# ARM A -- "undistilled 4-step": the step-0 student checkpoint (= teacher
# initialisation) through the UNCHANGED grids/eval/ode_panel32_runner.py, i.e.
# the same rungs, sampler, clean fill, Infinity-RoPE, seeds and packaging as the
# published step-500 KL/MSE rows.  Only --checkpoint/--model-id/--output differ.
#
# One node, four GPUs; GPU g works through context shard g (8 contexts x 9
# actions = 72 videos).  Fully resumable: the runner retains a video only when
# its sidecar fingerprint (checkpoint, config, runner, bundle, seed, rungs) and
# file hash match; resubmit the same command after a walltime kill.
#
#   sbatch arm_a_teacher4.sbatch                       # 1 node (default)
#   DEC_NODES=2 sbatch --array=0-1 arm_a_teacher4.sbatch   # optional 2-node split
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-armA-teacher4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --mem=240G
#SBATCH --time=02:30:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -euo pipefail
source "${DEC_ENV:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env.sh}"

NODES=${DEC_NODES:-1}
NODE_INDEX=${DEC_NODE_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
TOTAL=$((NODES * 4))
[ "$NODE_INDEX" -ge 0 ] && [ "$NODE_INDEX" -lt "$NODES" ] || dec_die "node index $NODE_INDEX outside 0..$((NODES - 1))"
MODEL_ID=$ARM_A_ID
OBJECTIVE=undistilled_step0
ARM_DIR=$DEC_ROOT/$MODEL_ID
OUTPUT=$ARM_DIR/fleet30s/$MODEL_ID
LOGS=$ARM_DIR/logs
MARKERS=$ARM_DIR/shard_markers
STAGE=/tmp/arrwm_dec_${SLURM_JOB_ID:?run under Slurm}

dec_require_inputs "$STEP0_CKPT"
[ "$(sha256sum "$RUNNER" | cut -d' ' -f1)" = "$RUNNER_SHA256" ] || dec_die "runner hash changed: $RUNNER"
mkdir -p "$OUTPUT" "$LOGS" "$MARKERS"
dec_generation_env
[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sort -u | wc -l)" -eq 4 ] || dec_die "need four GPUs"
trap 'dec_cleanup_stage "$STAGE"' EXIT

echo "DEC_ARM_A_START model=$MODEL_ID node=$NODE_INDEX/$NODES shards=$TOTAL job=$SLURM_JOB_ID host=$(hostname) $(date -Is)"
if [ "$NODES" -eq 1 ]; then dec_park_orphans "$OUTPUT" 0; else dec_park_orphans "$OUTPUT" 15; fi
dec_stage_assets "$STAGE" "$STEP0_CKPT"
echo "staged assets $(date -Is)"

COMMON=(
  --panel-manifest "$PANEL" --source-provenance "$SOURCE" --bundle-index "$BUNDLES"
  --checkpoint "$STAGE/student.pt" --teacher-checkpoint "$STAGE/causal_lora_step0005000.pt"
  --config "$GEN_CONFIG" --wan-model-root "$STAGE" --output "$OUTPUT"
  --model-id "$MODEL_ID" --objective "$OBJECTIVE" --shard-count "$TOTAL"
)

run_lane() {
  local gpu=$1 shard=$2 action attempt rc marker log
  log=$LOGS/shard${shard}of${TOTAL}.log
  for action in "${DEC_ACTIONS[@]}"; do
    marker=$MARKERS/${action}.shard${shard}of${TOTAL}.COMPLETE
    if [ -s "$marker" ]; then echo "lane gpu$gpu shard$shard action $action: marker present"; continue; fi
    rc=0
    for attempt in 1 2; do
      rc=0
      echo "=== $(date -Is) job=$SLURM_JOB_ID gpu=$gpu shard=$shard action=$action attempt=$attempt" >>"$log"
      CUDA_VISIBLE_DEVICES=$gpu "$PY" "$RUNNER" "${COMMON[@]}" \
        --action "$action" --shard-index "$shard" >>"$log" 2>&1 || rc=$?
      [ "$rc" -eq 0 ] && break
      echo "lane gpu$gpu shard$shard action $action attempt $attempt FAILED rc=$rc (see $log)"
    done
    [ "$rc" -eq 0 ] || return 1
    printf 'model=%s\naction=%s\nshard=%s/%s\njob_id=%s\ncompleted=%s\n' \
      "$MODEL_ID" "$action" "$shard" "$TOTAL" "$SLURM_JOB_ID" "$(date -Is)" >"$marker"
    echo "lane gpu$gpu shard$shard action $action complete $(date -Is)"
  done
}

pids=()
for gpu in 0 1 2 3; do
  ( run_lane "$gpu" $((NODE_INDEX * 4 + gpu)) ) &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done

pairs=$(dec_count_pairs "$OUTPUT")
markers=$(find "$MARKERS" -name "*of${TOTAL}.COMPLETE" -size +0c | wc -l)
echo "DEC_ARM_A_STATUS videos_with_sidecar=$pairs/288 shard_markers=$markers/$((TOTAL * 9)) lane_failure=$failed $(date -Is)"
if [ "$failed" -ne 0 ]; then
  tail -n 40 "$LOGS"/shard*of${TOTAL}.log >&2 || true
  echo "DEC_ARM_A_INCOMPLETE: fix the error above (or simply resubmit after a walltime kill)"; exit 1
fi
if [ "$pairs" -eq 288 ]; then
  printf 'videos=288\njob_id=%s\ncompleted=%s\n' "$SLURM_JOB_ID" "$(date -Is)" >"$ARM_DIR/GENERATION_COMPLETE"
  echo "DEC_ARM_A_COMPLETE videos=288 output=$OUTPUT"
else
  echo "DEC_ARM_A_PARTIAL videos=$pairs/288 (other nodes of a multi-node run may still be writing)"
fi
