#!/bin/bash
# ARM B, QUARTER PANEL (new file, 2026-12-03) -- contexts from DEC_CONTEXTS only.
# ARM B -- "teacher, 20 steps": the LoRA-merged teacher (no student overlay)
# sampled with its own deterministic 20-step Euler schedule, on the same panel
# I/O and the same rollout path (generate_ar: 21-frame span, Infinity-RoPE,
# clean fill, t=0 commit) as the four-step rows.  See README.md for the design
# choice and the alternative.  New code: grids/eval/dec/teacher_panel32_runner.py.
#
# One node, four GPUs, ONE process per GPU (model loaded once) working through
# 8 contexts x 9 actions = 72 videos.  Resumable per video via the sidecar
# fingerprint; a process stops STARTING videos shortly before the walltime, so
# a kill loses nothing.  Exit code 3 = incomplete, resubmit the same command.
#
#   sbatch arm_b_teacher20.sbatch                          # 1 node (default)
#   DEC_NODES=2 sbatch --array=0-1 arm_b_teacher20.sbatch  # 2 nodes, half the wall time
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-armB-t20-quarter
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --mem=240G
#SBATCH --time=01:40:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -euo pipefail
source "${DEC_ENV:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env.sh}"

: "${DEC_CONTEXTS:?set DEC_CONTEXTS=ctx1,ctx2,...}"
NCTX=$(echo "$DEC_CONTEXTS" | tr "," "\n" | grep -c .)
EXPECT=$((NCTX * 9))
NODES=${DEC_NODES:-1}
NODE_INDEX=${DEC_NODE_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
TOTAL=$((NODES * 4))
[ "$NODE_INDEX" -ge 0 ] && [ "$NODE_INDEX" -lt "$NODES" ] || dec_die "node index $NODE_INDEX outside 0..$((NODES - 1))"
MODEL_ID=$ARM_B_ID
STEPS=${DEC_TEACHER_STEPS:-20}
ARM_DIR=$DEC_ROOT/$MODEL_ID
OUTPUT=$ARM_DIR/fleet30s/$MODEL_ID
LOGS=$ARM_DIR/logs
STAGE=/tmp/arrwm_dec_${SLURM_JOB_ID:?run under Slurm}
TEACHER_RUNNER=$DEC_PYDIR/teacher_panel32_runner.py
VIDEO_SECONDS=${DEC_VIDEO_SECONDS:-420}     # do not start a video with less than this left

dec_require_inputs "$TEACHER_RUNNER"
[ "$(sha256sum "$RUNNER" | cut -d' ' -f1)" = "$RUNNER_SHA256" ] || dec_die "runner hash changed: $RUNNER"
mkdir -p "$OUTPUT" "$LOGS"
dec_generation_env
[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sort -u | wc -l)" -eq 4 ] || dec_die "need four GPUs"
trap 'dec_cleanup_stage "$STAGE"' EXIT

END=$(dec_job_end_epoch)
DEADLINE=0
[ "$END" -gt 0 ] && DEADLINE=$((END - 240))
echo "DEC_ARM_B_START model=$MODEL_ID steps=$STEPS node=$NODE_INDEX/$NODES shards=$TOTAL job=$SLURM_JOB_ID host=$(hostname) deadline_epoch=$DEADLINE $(date -Is)"
dec_stage_assets "$STAGE"
echo "staged assets $(date -Is)"

pids=()
for gpu in 0 1 2 3; do
  shard=$((NODE_INDEX * 4 + gpu))
  (
    echo "=== $(date -Is) job=$SLURM_JOB_ID gpu=$gpu shard=$shard/$TOTAL" >>"$LOGS/shard${shard}of${TOTAL}.log"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$TEACHER_RUNNER" \
      --panel-manifest "$PANEL" --source-provenance "$SOURCE" --bundle-index "$BUNDLES" \
      --teacher-checkpoint "$STAGE/causal_lora_step0005000.pt" \
      --config "$GEN_CONFIG" --wan-model-root "$STAGE" --output "$OUTPUT" \
      --model-id "$MODEL_ID" --objective teacher_euler --steps "$STEPS" --actions all \
      --contexts "$DEC_CONTEXTS" \
      --shard-count "$TOTAL" --shard-index "$shard" \
      --deadline-epoch "$DEADLINE" --estimated-video-seconds "$VIDEO_SECONDS" \
      --report "$LOGS/report_shard${shard}of${TOTAL}_${SLURM_JOB_ID}.json" \
      >>"$LOGS/shard${shard}of${TOTAL}.log" 2>&1
  ) &
  pids+=("$!")
done
worst=0
for pid in "${pids[@]}"; do
  rc=0; wait "$pid" || rc=$?
  [ "$rc" -gt "$worst" ] && worst=$rc
done

pairs=$(dec_count_pairs "$OUTPUT")
echo "DEC_ARM_B_STATUS videos_with_sidecar=$pairs/$EXPECT worst_lane_rc=$worst $(date -Is)"
grep -h "TEACHER_PANEL32_\|sec/chunk" "$LOGS"/shard*of${TOTAL}.log | tail -n 12 || true
if [ "$worst" -eq 3 ]; then
  echo "DEC_ARM_B_INCOMPLETE: walltime guard stopped new videos; resubmit the same command to resume"; exit 3
elif [ "$worst" -ne 0 ]; then
  tail -n 40 "$LOGS"/shard*of${TOTAL}.log >&2 || true
  echo "DEC_ARM_B_FAILED rc=$worst"; exit 1
fi
if [ "$pairs" -ge "$EXPECT" ]; then
  printf 'videos=%s\ncontexts=%s\nsteps=%s\njob_id=%s\ncompleted=%s\n' "$pairs" "$DEC_CONTEXTS" "$STEPS" "$SLURM_JOB_ID" "$(date -Is)" >"$ARM_DIR/GENERATION_COMPLETE_SUBSET"
  echo "DEC_ARM_B_SUBSET_COMPLETE videos=$pairs contexts=$DEC_CONTEXTS output=$OUTPUT"
else
  echo "DEC_ARM_B_PARTIAL videos=$pairs/$EXPECT (other nodes of a multi-node run may still be writing)"
fi
