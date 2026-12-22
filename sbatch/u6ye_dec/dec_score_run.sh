#!/bin/bash
# Generalised Panel32 candidate scoring: setup -> metric producers -> phase 1
# merge -> direct relocation -> pre-adjudication -> provisional summary.
#
# This is sbatch/u6ye/ode_step500_eval_{setup,metric_array,phase1,
# direct_relocation_array,pre_adjudication}.sbatch run in ONE allocation for an
# arbitrary candidate list.  Every measurement command is the published one
# (unchanged scorers in the pinned runtime tree, family seat ours=ours_no_gan,
# frozen reference rows from panel32_v3_stage/eval_final, final vector control
# rule); only model IDs, row counts, paths and the python/torch-hub locations
# are parameters.  Payload only: run inside an allocation (dec_score.sbatch or
# dec_smoke.sbatch).  Every stage is marker-guarded, so re-running resumes.
#
# Required env: CANDIDATES (csv of model IDs), SCORE_OUT (output directory)
# Optional env: CANDIDATE_ROOTS ("id=dir,id=dir"; default
#                 $DEC_ROOT/<id>/fleet30s/<id>),
#               SCORE_GPUS ("0 1 2 3"), GPU_SHARDS (4), CPU_SHARDS (8),
#               SUBSET_UIDS + ALLOW_MISSING=1 (smoke subset mode),
#               SCORE_STREAMS (2 = two producer streams in parallel),
#               SCORE_STOP_AFTER=SETUP (CPU-only preflight of fleets and manifests)
set -euo pipefail
source "${DEC_ENV:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env.sh}"

: "${CANDIDATES:?set CANDIDATES=model_a,model_b}"
: "${SCORE_OUT:?set SCORE_OUT=/projects/u6ye/as1748.u6ye/iclr_dec/scoring/<tag>}"
case "$SCORE_OUT" in "$DEC_ROOT"/*) ;; *) dec_die "SCORE_OUT must be under $DEC_ROOT" ;; esac
OUT=$SCORE_OUT
SUBSET_UIDS=${SUBSET_UIDS:-}
ALLOW_MISSING=${ALLOW_MISSING:-0}
read -r -a GPUS <<<"${SCORE_GPUS:-0 1 2 3}"
NGPU=${#GPUS[@]}
GPU_SHARDS=${GPU_SHARDS:-4}
CPU_SHARDS=${CPU_SHARDS:-8}
DR_SHARDS=32                       # as published (merge validates exact coverage)
DR_PARALLEL=${DR_PARALLEL:-16}
STREAMS=${SCORE_STREAMS:-2}
CONFIG=$OUT/panel32_candidates_eval_config.json
REFS=ours_no_gan,lingbot,dreamx,matrixgame2,minwm,yume5b
ALL_MODELS=$REFS,$CANDIDATES
TOOLS=$DEC_PYDIR/score_tools.py
CACHE=/tmp/arrwm_dec_score_${SLURM_JOB_ID:-$$}

dec_require_inputs "$REF_MANIFEST" "$REF_OLD/cpu_endpoints.csv" "$REF_OLD/cpu_windows.csv" \
  "$DEC_DINO" "$DEC_COTRACKER" "$TOOLS" "$DEC_PYDIR/prepare_candidates_eval.py"
[ -d "$DEC_TORCH_HOME/hub/facebookresearch_co-tracker_main" ] || dec_die "CoTracker hub repo missing"
[ -d "$DEC_HF_HOME/hub/models--Qwen--Qwen3-VL-8B-Instruct" ] || dec_die "Qwen3-VL-8B cache missing"
[ -d "$DEC_HF_HOME/hub/models--PekingU--rtdetr_r50vd" ] || dec_die "RT-DETR cache missing"
mkdir -p "$OUT/logs" "$OUT/markers" "$OUT/candidate_inventory" "$OUT/long_relocation" \
  "$OUT/conjuration_v2_audit" "$OUT/conjuration_v2_full_window/score_shards" \
  "$OUT/conjuration_v2_full_window/evidence"
dec_scoring_env "$CONFIG" "$CANDIDATES" "$CACHE"
trap 'case "$CACHE" in /tmp/arrwm_dec_score_*) [ ! -e "$CACHE" ] || find "$CACHE" -xdev -depth -delete ;; esac' EXIT
[ -n "$SUBSET_UIDS" ] && export FLEET30S_UIDS="$SUBSET_UIDS"
cd "$CODE"

# The shard layout is part of the on-disk state; refuse to mix layouts.
SHARD_CONFIG="gpu_shards=$GPU_SHARDS cpu_shards=$CPU_SHARDS candidates=$CANDIDATES subset=$SUBSET_UIDS allow_missing=$ALLOW_MISSING"
if [ -s "$OUT/logs/shard_config.txt" ]; then
  [ "$(cat "$OUT/logs/shard_config.txt")" = "$SHARD_CONFIG" ] || dec_die \
    "$OUT was started with '$(cat "$OUT/logs/shard_config.txt")'; now '$SHARD_CONFIG'. Use a new SCORE_OUT."
else
  echo "$SHARD_CONFIG" >"$OUT/logs/shard_config.txt"
fi

stage_done() { [ -s "$OUT/logs/$1.COMPLETE" ]; }
stage_mark() { printf 'completed=%s\njob=%s\n' "$(date -Is)" "${SLURM_JOB_ID:-none}" >"$OUT/logs/$1.COMPLETE"; echo "DEC_SCORE_STAGE_COMPLETE $1 $(date -Is)"; }
subset_uids_flag=(); [ -n "$SUBSET_UIDS" ] && subset_uids_flag=(--uids "$SUBSET_UIDS")
allow_missing_flag=(); [ "$ALLOW_MISSING" = 1 ] && allow_missing_flag=(--allow-missing)

echo "DEC_SCORE_START candidates=$CANDIDATES out=$OUT gpus=${GPUS[*]} gpu_shards=$GPU_SHARDS cpu_shards=$CPU_SHARDS subset='${SUBSET_UIDS}' allow_missing=$ALLOW_MISSING $(date -Is)"

# ------------------------------------------------------------------ setup
if ! stage_done SETUP; then
  candidate_args=()
  IFS=, read -r -a candidate_list <<<"$CANDIDATES"
  for model in "${candidate_list[@]}"; do
    root=$DEC_ROOT/$model/fleet30s/$model
    if [ -n "${CANDIDATE_ROOTS:-}" ]; then
      IFS=, read -r -a root_items <<<"$CANDIDATE_ROOTS"
      for item in "${root_items[@]}"; do [ "${item%%=*}" = "$model" ] && root=${item#*=}; done
    fi
    [ -d "$root" ] || dec_die "candidate fleet directory missing: $root"
    candidate_args+=(--candidate "$model=$root")
  done
  context_flag=(); [ -n "$SUBSET_UIDS" ] && context_flag=(--contexts "$SUBSET_UIDS")
  "$PY" "$DEC_PYDIR/prepare_candidates_eval.py" \
    --manifest "$PANEL" --source-provenance "$SOURCE" --fleet-root "$REF_FLEET" \
    "${candidate_args[@]}" --output "$CONFIG" --verify-media \
    "${context_flag[@]}" "${allow_missing_flag[@]}" >"$OUT/logs/prepare_config.log"
  if [ "$ALLOW_MISSING" != 1 ]; then
    "$PY" grids/eval/panel32_validate_generations.py \
      --config "$CONFIG" --models "$CANDIDATES" "${context_flag[@]}" \
      --report "$OUT/generation_validation_candidates.json" \
      >"$OUT/logs/generation_validation_candidates.log"
  fi
  for stage in manifest decode enrich; do
    "$PY" grids/eval/final_v2_iclr.py --out "$OUT/candidate_inventory" --stage "$stage" \
      >"$OUT/logs/candidate_${stage}.log"
  done
  "$PY" "$TOOLS" combine-manifest --references "$REF_MANIFEST" \
    --candidates "$OUT/candidate_inventory/video_manifest.csv" --out "$OUT" \
    --models "$CANDIDATES" "${subset_uids_flag[@]}" "${allow_missing_flag[@]}" \
    | tee "$OUT/logs/combine_manifest.log"
  stage_mark SETUP
fi
# Login-node preflight: SCORE_STOP_AFTER=SETUP validates fleets/sidecars and
# builds the manifests (CPU only, a few seconds per candidate video) and stops.
if [ "${SCORE_STOP_AFTER:-}" = SETUP ]; then echo "DEC_SCORE_STOPPED_AFTER_SETUP out=$OUT"; exit 0; fi

# ------------------------------------------------------- metric producers
# usage: run_task TASK SHARDS GPU_OFFSET  (returns non-zero if any shard failed)
# Every producer caches per video (hash-checked), so a failed shard is retried
# in place up to SCORE_ATTEMPTS times before the task is declared failed.
run_task() {
  local task=$1 shards=$2 offset=${3:-0} shard gpu marker failed log pids=() labels=() rc=0 i
  local -a cmd
  mkdir -p "$OUT/logs/$task"
  for shard in $(seq 0 $((shards - 1))); do
    marker=$OUT/markers/${task}_shard${shard}of${shards}.COMPLETE
    failed=$OUT/markers/${task}_shard${shard}of${shards}.FAILED
    log=$OUT/logs/$task/shard${shard}.log
    [ -f "$marker" ] && continue
    rm -f "$failed"
    gpu=${GPUS[$(((shard + offset) % NGPU))]}
    case "$task" in
      cpu)
        cmd=("$PY" grids/eval/final_v2_cpu.py --out "$OUT" --models "$CANDIDATES"
             --shard-index "$shard" --shard-count "$shards") ;;
      style)
        cmd=(env CUDA_VISIBLE_DEVICES="$gpu" "$PY" grids/eval/final_v2_style.py
             --out "$OUT" --models "$CANDIDATES" --shard-index "$shard" --shard-count "$shards") ;;
      control)
        cmd=(env CUDA_VISIBLE_DEVICES="$gpu" "$PY" grids/eval/final_v2_control.py
             --out "$OUT" --models "$CANDIDATES" --shard-index "$shard" --shard-count "$shards") ;;
      geometry)
        cmd=(env CUDA_VISIBLE_DEVICES="$gpu" "$PY" grids/eval/final_v3_quality_gpu.py
             --out "$OUT" --metric geometry --models "$CANDIDATES"
             --shard-index "$shard" --shard-count "$shards") ;;
      conjuration-audit)
        cmd=(env CUDA_VISIBLE_DEVICES="$gpu" "$PY" grids/eval/panel32_conjuration_v2_audit.py
             --eval-root "$OUT" --output "$OUT/conjuration_v2_audit"
             --models "$CANDIDATES" --shard-index "$shard" --shard-count "$shards") ;;
      conjuration-full-window)
        cmd=(env CUDA_VISIBLE_DEVICES="$gpu" "$PY"
             grids/eval/panel32_conjuration_v2_full_window_triage.py score
             --manifest "$OUT/candidate_video_manifest.csv"
             --output "$OUT/conjuration_v2_full_window/score_shards/shard$(printf '%03d' "$shard").csv"
             --evidence-dir "$OUT/conjuration_v2_full_window/evidence"
             --shard-index "$shard" --shard-count "$shards" --queue-threshold 0.10) ;;
      longreloc)
        cmd=(env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
             "$PY" grids/eval/iclr_long_relocation.py
             --manifest "$OUT/candidate_video_manifest.csv" --out "$OUT/long_relocation"
             --shard-index "$shard" --shard-count "$shards" --workers 4) ;;
      *) dec_die "unknown task $task" ;;
    esac
    (
      for attempt in $(seq 1 "${SCORE_ATTEMPTS:-3}"); do
        echo "=== ${task} shard ${shard}/${shards} attempt ${attempt} $(date -Is)" >>"$log"
        arc=0
        "${cmd[@]}" >>"$log" 2>&1 || arc=$?
        if [ "$arc" -eq 0 ]; then touch "$marker"; exit 0; fi
        echo "=== attempt ${attempt} failed rc=${arc} $(date -Is)" >>"$log"
        sleep 3
      done
      touch "$failed"; exit 1
    ) &
    pids+=("$!"); labels+=("${task}_shard${shard}")
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "FAILED ${labels[$i]} (see $OUT/logs/$task)" >&2; rc=1; }
  done
  echo "DEC_SCORE_TASK task=$task shards=$shards rc=$rc $(date -Is)"
  return "$rc"
}

run_stream() { local task; for task in "$@"; do run_task "$task" "$GPU_SHARDS" "${STREAM_OFFSET:-0}" || return 1; done; }

if ! stage_done METRICS; then
  rc=0
  LONG_SHARDS=4; [ "$CPU_SHARDS" -lt 4 ] && LONG_SHARDS=$CPU_SHARDS
  ( run_task cpu "$CPU_SHARDS" && run_task longreloc "$LONG_SHARDS" ) & cpu_pid=$!
  if [ "$STREAMS" -ge 2 ]; then
    # Two producer streams share the GPUs; the two Qwen users (geometry,
    # conjuration-full-window) are placed so they do not overlap.
    ( STREAM_OFFSET=0 run_stream geometry control style ) & s1=$!
    ( STREAM_OFFSET=$((NGPU > 1 ? 1 : 0)) run_stream conjuration-audit conjuration-full-window ) & s2=$!
    wait "$s1" || rc=1
    wait "$s2" || rc=1
  else
    run_stream style control geometry conjuration-audit conjuration-full-window || rc=1
  fi
  wait "$cpu_pid" || rc=1
  if [ "$rc" -ne 0 ]; then
    echo "DEC_SCORE_METRICS_FAILED; failing shard logs:" >&2
    for marker in "$OUT"/markers/*.FAILED; do
      [ -e "$marker" ] || continue
      name=$(basename "$marker" .FAILED); task=${name%_shard*}; shard=${name#*_shard}; shard=${shard%of*}
      echo "---- $name" >&2; tail -n 25 "$OUT/logs/$task/shard${shard}.log" >&2 || true
    done
    exit 1
  fi
  echo "$LONG_SHARDS" >"$OUT/logs/long_shards.txt"
  stage_mark METRICS
fi

# --------------------------------------------------------------- phase 1
export FLEET30S_MODELS="$ALL_MODELS"
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
if ! stage_done PHASE1; then
  "$PY" "$TOOLS" combine-cpu --out "$OUT" --old "$REF_OLD" --models "$CANDIDATES" \
    --shards "$CPU_SHARDS" "${subset_uids_flag[@]}" | tee "$OUT/logs/combine_cpu.log"
  "$PY" grids/eval/final_v2_summarize.py --out "$OUT" >"$OUT/logs/cpu_summary.log"
  "$PY" "$TOOLS" merge-gpu --out "$OUT" | tee "$OUT/logs/merge_gpu.log"
  if [ "$ALLOW_MISSING" = 1 ] || [ -n "$SUBSET_UIDS" ]; then
    "$PY" "$TOOLS" vector-control --allow-partial \
      --raw-control "$OUT/control_windows.csv" --output "$OUT/control_window_scored.csv" \
      >"$OUT/logs/vector_control.log"
    expected_flags=()
  else
    "$PY" grids/eval/panel32_score_vector_control.py \
      --raw-control "$OUT/control_windows.csv" --output "$OUT/control_window_scored.csv" \
      >"$OUT/logs/vector_control.log"
    counts=$("$PY" "$TOOLS" expected-counts --out "$OUT")
    scenes=$(echo "$counts" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["scenes"])')
    nmodels=$(echo "$counts" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["models"])')
    expected_flags=(--expected-scenes "$scenes" --expected-models "$nmodels")
  fi
  "$PY" grids/eval/iclr_long_relocation.py --out "$OUT/long_relocation" --merge \
    "${expected_flags[@]}" >"$OUT/logs/long_relocation_merge.log"
  "$PY" grids/eval/iclr_dense_relocation_gate.py \
    --events "$OUT/long_relocation/long_relocation_events.csv" \
    --manifest "$OUT/candidate_video_manifest.csv" \
    --out "$OUT/long_relocation/long_relocation_dense.csv" \
    --workers 32 --boundary-only >"$OUT/logs/long_relocation_dense.log"
  "$PY" "$TOOLS" merge-conjuration-audit --out "$OUT" \
    --dir "$OUT/conjuration_v2_audit" --shards "$GPU_SHARDS" \
    | tee "$OUT/logs/conjuration_audit_merge.log"
  stage_mark PHASE1
fi

# ---------------------------------------------------- direct relocation
if ! stage_done DIRECT_RELOCATION; then
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  rc=0
  shard=0
  while [ "$shard" -lt "$DR_SHARDS" ]; do
    pids=()
    for lane in $(seq 0 $((DR_PARALLEL - 1))); do
      s=$((shard + lane)); [ "$s" -lt "$DR_SHARDS" ] || break
      if [ -s "$OUT/direct_relocation_shards/shard_$(printf '%03d' "$s").COMPLETE" ]; then continue; fi
      (
        for attempt in 1 2 3; do
          "$PY" grids/eval/panel32_direct_relocation_shard.py \
            --out "$OUT" --shard-index "$s" --shard-count "$DR_SHARDS" \
            >>"$OUT/logs/direct_relocation_shard${s}.log" 2>&1 && exit 0
          sleep 3
        done
        exit 1
      ) &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    shard=$((shard + DR_PARALLEL))
  done
  [ "$rc" -eq 0 ] || { tail -n 20 "$OUT"/logs/direct_relocation_shard*.log >&2; dec_die "direct relocation failed"; }
  stage_mark DIRECT_RELOCATION
fi

# ------------------------------------------------------ pre-adjudication
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
if ! stage_done PRE_ADJUDICATION; then
  "$PY" grids/eval/panel32_direct_relocation_shard.py \
    --out "$OUT" --shard-count "$DR_SHARDS" --merge >"$OUT/logs/direct_relocation_merge.log"
  abrupt=$("$PY" "$TOOLS" count-abrupt --dense "$OUT/long_relocation/long_relocation_dense.csv")
  if [ "$abrupt" -gt 0 ]; then
    mkdir -p "$OUT/long_relocation/audit/candidates"
    "$PY" grids/eval/render_iclr_relocation_candidates.py \
      --events "$OUT/long_relocation/long_relocation_dense.csv" \
      --manifest "$OUT/candidate_video_manifest.csv" \
      --out "$OUT/long_relocation/audit/candidates" --abrupt-only \
      >"$OUT/logs/long_relocation_candidates.log"
  fi
  candidate_count=$("$PY" "$TOOLS" count-rows --csv "$OUT/conjuration_v2_audit/all_candidates.csv")
  "$PY" grids/eval/panel32_conjuration_v2_review.py merge \
    --manifest "$OUT/candidate_video_manifest.csv" \
    --candidates "$OUT/conjuration_v2_audit" \
    --output "$OUT/conjuration_v2_audit/conjuration_v2_adjudication.csv" \
    >"$OUT/logs/conjuration_v2_review_merge.log"
  "$PY" grids/eval/panel32_conjuration_v2_review.py render \
    --manifest "$OUT/candidate_video_manifest.csv" \
    --candidates "$OUT/conjuration_v2_audit/conjuration_v2_adjudication.csv" \
    --output "$OUT/conjuration_v2_audit/review" \
    >"$OUT/logs/conjuration_v2_review_render.log"
  "$PY" grids/eval/panel32_conjuration_v2_full_window_triage.py merge \
    --manifest "$OUT/candidate_video_manifest.csv" \
    --shards "$OUT/conjuration_v2_full_window/score_shards" \
    --output "$OUT/conjuration_v2_full_window" \
    >"$OUT/logs/conjuration_v2_full_window_merge.log"
  full_window_count=$("$PY" "$TOOLS" count-rows --csv "$OUT/conjuration_v2_full_window/human_hand_adjudication.csv")
  printf 'abrupt_long_relocation_candidates=%s\nconjuration_candidates=%s\nfull_window_human_hand_candidates=%s\n' \
    "$abrupt" "$candidate_count" "$full_window_count" >"$OUT/logs/adjudication_required.txt"
  cat "$OUT/logs/adjudication_required.txt"
  stage_mark PRE_ADJUDICATION
fi

# ------------------------------------------- provisional automatic table
"$PY" "$TOOLS" provisional --out "$OUT" --eval-config "$CONFIG" --models "$CANDIDATES" \
  --output "$OUT/provisional_auto_axes.csv" | tee "$OUT/logs/provisional_auto_axes.log"
stage_mark PROVISIONAL
echo "DEC_SCORE_COMPLETE candidates=$CANDIDATES out=$OUT $(date -Is)"
echo "Raw evidence: control_windows.csv (g0,g1,magnitude,cosine,sampled_indices), control_window_scored.csv,"
echo "  style_windows.csv, geometry_windows.csv + geometry/*.json (p_uncanny_raw), cpu_windows.csv / cpu_endpoints_scored.csv (blur),"
echo "  relocation_pair_evidence.csv (inliers per peer), relocation_panel_rows.csv, long_relocation/*.csv + scenes/*.json,"
echo "  conjuration_v2_audit/{records,evidence,all_candidates.csv}, conjuration_v2_full_window/{score_shards,evidence}"
echo "Human step next: fill conjuration_v2_audit/conjuration_v2_adjudication.csv and"
echo "  conjuration_v2_full_window/human_hand_adjudication.csv (and long_relocation_adjudication.csv if abrupt>0),"
echo "  then run dec_finalize.sbatch."
