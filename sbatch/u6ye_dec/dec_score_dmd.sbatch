#!/bin/bash
# Score ARM C (engine-path DMD candidate, default ours_mseinit) against the
# frozen six-family Panel32 reference, exactly like the published rows:
#   * setup with the ENGINE sidecar schema (prepare_engine_candidates_eval.py:
#     every video must match the published ours_no_gan sidecar of the same
#     context/action in everything except the checkpoint);
#   * all producers, phase 1, direct relocation, pre-adjudication and the
#     automatic-axis preview through the unchanged dec_score_run.sh, i.e. the
#     scorers of the pinned runtime tree (the only tree holding every scorer,
#     including panel32_score_vector_control.py): family seat ours_no_gan,
#     vector control rule, DINOv2 style, Qwen geometry, HF panel, direct and
#     temporal relocation -- byte-identical code to what scored the DMD rows,
#     except final_v2_style.py's DINO file location (same weights);
#   * CONJURATION: the published DMD rows were proposed by the EARLIER audit
#     (32 salient mobile classes, no full-window triage); the runtime tree holds
#     the later 80-class audit + Qwen full-window triage used for the step-500
#     ODE rows.  Both are produced: dec_score_run.sh writes the step-500-style
#     queues (conjuration_v2_audit/, conjuration_v2_full_window/), and this
#     script additionally runs the DMD-era audit in place from the scratch tree
#     (hash-pinned) into conjuration_dmd_era/ with its own review sheets.
#     Use the DMD-era queue for a row comparable with ours_no_gan.
#
#   sbatch dec_score_dmd.sbatch        (add --exclusive / --dependency=afterok:<arm C job>)
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-score-dmdmse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --mem=400G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -euo pipefail
source "${DEC_ENV_DMD:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env_dmd.sh}"

JOB=${SLURM_JOB_ID:?run under Slurm}
export CANDIDATES=$ARM_C_ID
export SCORE_OUT=${SCORE_OUT:-$DEC_ROOT/scoring/dmd_${ARM_C_TAG}}
export SCORE_GPUS="0 1 2 3" GPU_SHARDS=4 CPU_SHARDS=8 SCORE_STREAMS=${SCORE_STREAMS:-2}
OUT=$SCORE_OUT
CONFIG=$OUT/panel32_candidates_eval_config.json
TOOLS=$DEC_PYDIR/score_tools.py
ERA=$OUT/conjuration_dmd_era
PRE_CACHE=/tmp/arrwm_dec_score_pre_${JOB}
case "$OUT" in "$DEC_ROOT"/*) ;; *) dec_die "SCORE_OUT must be under $DEC_ROOT" ;; esac
[ -s "$ARM_C_DIR/GENERATION_COMPLETE" ] || dec_die "Arm C generation is not complete: $ARM_C_DIR/GENERATION_COMPLETE missing"
[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sort -u | wc -l)" -eq 4 ] || dec_die "need four GPUs"
dec_require_inputs "$REF_MANIFEST" "$TOOLS" "$DEC_PYDIR/prepare_engine_candidates_eval.py" "$DEC_SCRIPTS/dec_score_run.sh"
dec_verify_pins "$ENGINE_ROOT" "${ERA_PINS[@]}"
mkdir -p "$OUT/logs" "$OUT/candidate_inventory" "$ERA/logs" "$ERA/markers"
echo "DEC_SCORE_DMD_START job=$JOB host=$(hostname) candidate=$CANDIDATES fleet=$ARM_C_FLEET out=$OUT $(date -Is)"

# ------------------------------------------------- setup (engine sidecars)
if [ ! -s "$OUT/logs/SETUP.COMPLETE" ]; then
  (
    dec_scoring_env "$CONFIG" "$CANDIDATES" "$PRE_CACHE"
    cd "$CODE"
    "$PY" "$DEC_PYDIR/prepare_engine_candidates_eval.py" \
      --manifest "$PANEL" --source-provenance "$SOURCE" --fleet-root "$REF_FLEET" \
      --candidate "$ARM_C_ID=$ARM_C_TAG=$ARM_C_FLEET" --output "$CONFIG" --verify-media \
      >"$OUT/logs/prepare_config.log"
    "$PY" grids/eval/panel32_validate_generations.py \
      --config "$CONFIG" --models "$CANDIDATES" \
      --report "$OUT/generation_validation_candidates.json" \
      >"$OUT/logs/generation_validation_candidates.log"
    for stage in manifest decode enrich; do
      "$PY" grids/eval/final_v2_iclr.py --out "$OUT/candidate_inventory" --stage "$stage" \
        >"$OUT/logs/candidate_${stage}.log"
    done
    "$PY" "$TOOLS" combine-manifest --references "$REF_MANIFEST" \
      --candidates "$OUT/candidate_inventory/video_manifest.csv" --out "$OUT" \
      --models "$CANDIDATES" | tee "$OUT/logs/combine_manifest.log"
  )
  printf 'completed=%s\njob=%s\nsetup=dec_score_dmd.sbatch (engine sidecar schema)\n' "$(date -Is)" "$JOB" >"$OUT/logs/SETUP.COMPLETE"
  echo "DEC_SCORE_STAGE_COMPLETE SETUP (engine) $(date -Is)"
fi
case "$PRE_CACHE" in /tmp/arrwm_dec_score_pre_*) [ ! -e "$PRE_CACHE" ] || find "$PRE_CACHE" -xdev -depth -delete ;; esac

# ---------------- DMD-era conjuration audit (background, scratch tree in place)
era_audit() {
  local lane attempt rc marker log pids=() failed=0
  cd "$ENGINE_ROOT"
  export PATH="$(dirname "$PY"):$PATH" ARR="$ENGINE_ROOT"
  export PYTHONPATH="$ENGINE_ROOT/grids/eval:$ENGINE_ROOT/code_release"
  export TORCH_HOME="$DEC_TORCH_HOME" HF_HOME="$DEC_HF_HOME" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
  export XDG_CACHE_HOME="/tmp/arrwm_dec_era_${JOB}/xdg" TMPDIR="/tmp/arrwm_dec_era_${JOB}/tmp"
  mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
  for lane in 0 1 2 3; do
    marker=$ERA/markers/shard${lane}of4.COMPLETE
    log=$ERA/logs/shard${lane}.log
    [ -f "$marker" ] && continue
    (
      for attempt in 1 2 3; do
        echo "=== dmd-era audit shard ${lane}/4 attempt ${attempt} $(date -Is)" >>"$log"
        rc=0
        CUDA_VISIBLE_DEVICES=$lane "$PY" grids/eval/panel32_conjuration_v2_audit.py \
          --eval-root "$OUT" --output "$ERA" --windows 0,6,12,18,24 \
          --models "$CANDIDATES" --shard-index "$lane" --shard-count 4 >>"$log" 2>&1 || rc=$?
        if [ "$rc" -eq 0 ]; then touch "$marker"; exit 0; fi
        sleep 3
      done
      exit 1
    ) &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  [ "$failed" -eq 0 ] || return 1
  "$PY" grids/eval/panel32_conjuration_v2_review.py merge \
    --manifest "$OUT/candidate_video_manifest.csv" --candidates "$ERA" \
    --output "$ERA/conjuration_v2_adjudication.csv" >"$ERA/logs/review_merge.log" 2>&1
  "$PY" grids/eval/panel32_conjuration_v2_review.py render \
    --manifest "$OUT/candidate_video_manifest.csv" \
    --candidates "$ERA/conjuration_v2_adjudication.csv" \
    --output "$ERA/review" >"$ERA/logs/review_render.log" 2>&1
  printf 'completed=%s\njob=%s\naudit_sha256=%s\n' "$(date -Is)" "$JOB" \
    "$(sha256sum grids/eval/panel32_conjuration_v2_audit.py | cut -d' ' -f1)" >"$ERA/DMD_ERA_AUDIT.COMPLETE"
}
rc_era=0
if [ ! -s "$ERA/DMD_ERA_AUDIT.COMPLETE" ]; then
  ( era_audit ) >"$ERA/logs/era_audit_${JOB}.out" 2>&1 & pid_era=$!
else
  pid_era=
fi

# ---------------------------------------- everything else (unchanged pipeline)
rc_main=0
bash "$DEC_SCRIPTS/dec_score_run.sh" || rc_main=$?
if [ -n "$pid_era" ]; then wait "$pid_era" || rc_era=$?; fi
case "/tmp/arrwm_dec_era_${JOB}" in /tmp/arrwm_dec_era_*) [ ! -e "/tmp/arrwm_dec_era_${JOB}" ] || find "/tmp/arrwm_dec_era_${JOB}" -xdev -depth -delete ;; esac

era_rows=$("$PY" "$TOOLS" count-rows --csv "$ERA/conjuration_v2_adjudication.csv" 2>/dev/null || echo "?")
echo "DEC_SCORE_DMD_STATUS main_rc=$rc_main dmd_era_conjuration_rc=$rc_era dmd_era_candidates_to_review=$era_rows $(date -Is)"
if [ "$rc_era" -ne 0 ]; then
  tail -n 25 "$ERA"/logs/*.log >&2 || true
  echo "DEC_SCORE_DMD_WARNING: the DMD-era conjuration audit failed; resubmit to retry it (other stages are marker-guarded)"
fi
[ "$rc_main" -eq 0 ] && [ "$rc_era" -eq 0 ] || exit 1
echo "DEC_SCORE_DMD_COMPLETE out=$OUT"
echo "Human review for a row comparable with the published DMD rows: $ERA/conjuration_v2_adjudication.csv (sheets in $ERA/review),"
echo "  plus $OUT/long_relocation_adjudication.csv if adjudication_required.txt lists abrupt cuts; then dec_finalize_dmd.sbatch."
