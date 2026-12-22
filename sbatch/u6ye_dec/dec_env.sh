#!/bin/bash
# Single source of truth for the December ICLR panel arms on Isambard (u6ye).
# Sourced by every script in this directory.  Nothing here submits a job.
#
# WRITE location : $DEC_ROOT only (/projects/u6ye/as1748.u6ye/iclr_dec).
# READ-ONLY inputs: the hash-pinned runtime tree, panel assets, checkpoints and
#                   reference fleet under /projects/u6ye/u6qf, and the conda
#                   env / torch hub cache on /scratch/u6ye/as1748.u6ye.

: "${DEC_ROOT:=/projects/u6ye/as1748.u6ye/iclr_dec}"
: "${DEC_CODE:=$DEC_ROOT/code}"                       # new December files only
: "${DEC_SCRIPTS:=$DEC_CODE/sbatch/u6ye_dec}"
: "${DEC_PYDIR:=$DEC_CODE/grids/eval/dec}"

: "${RT_ROOT:=/projects/u6ye/u6qf/ode14e_straggler}"
: "${RT:=$RT_ROOT/runtime}"
: "${CODE:=$RT/ARRWM}"                                # pinned runtime tree (never edited)
: "${PY:=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python}"
: "${DEC_TORCH_HOME:=/scratch/u6ye/as1748.u6ye/torch_home}"
: "${DEC_HF_HOME:=$RT/hf_cache}"                      # Qwen3-VL-8B + RT-DETR
: "${DEC_DINO:=$DEC_TORCH_HOME/hub/checkpoints/dinov2_vits14_pretrain.pth}"
: "${DEC_COTRACKER:=$DEC_TORCH_HOME/hub/checkpoints/scaled_offline.pth}"

: "${PANEL:=$CODE/grids/eval/panel32_locked_v3.json}"
: "${SOURCE:=$RT/panel32_portable/panel32_source_provenance.json}"
: "${BUNDLES:=$RT/panel32_portable/panel32_seed_bundles.json}"
: "${GEN_CONFIG:=$CODE/configs/ar_eval_dmd_student.yaml}"
: "${RUNNER:=$CODE/grids/eval/ode_panel32_runner.py}"
: "${RUNNER_SHA256:=7cb5498b9eaab5c06ce4a5ea0a0a5cc30ef9e20643e292193138a2edd8aaeea1}"
: "${TEACHER_CKPT:=$RT/causal_lora_step0005000.pt}"
: "${TEACHER_BYTES:=4984681589}"
: "${STEP0_CKPT:=$RT_ROOT/run_rollkl10k1a_strict1/action_ode_step0000000.pt}"
: "${KL500_CKPT:=$RT_ROOT/run_rollkl10k1a_strict1/action_ode_step0000500.pt}"
: "${STUDENT_BYTES:=5966257917}"                      # both KL-run checkpoints
: "${WAN_SRC:=$RT/Wan2.1-T2V-1.3B}"
: "${KL500_FLEET:=$RT_ROOT/eval_step500_kl/fleet30s/ours_kl4rung}"

: "${REF_FLEET:=/projects/u6ye/u6qf/definitive_final_eval_videos}"
: "${REF_STAGE:=/projects/u6ye/u6qf/panel32_v3_stage}"
: "${REF_MANIFEST:=$REF_STAGE/eval_step500/video_manifest_references.csv}"
: "${REF_OLD:=$REF_STAGE/eval_final}"                 # frozen family-seat rows

: "${ARM_A_ID:=teacher_4step}"
: "${ARM_B_ID:=teacher_20step}"
DEC_ACTIONS=(F FR R BR B BL L FL N)

dec_die() { echo "DEC_FATAL: $*" >&2; exit 1; }

dec_require_inputs() {
  local file
  for file in "$PY" "$RUNNER" "$PANEL" "$SOURCE" "$BUNDLES" "$GEN_CONFIG" "$TEACHER_CKPT" "$@"; do
    [ -s "$file" ] || dec_die "missing input: $file"
  done
  [ -d "$WAN_SRC" ] || dec_die "missing Wan directory: $WAN_SRC"
  case "$DEC_ROOT" in /projects/u6ye/as1748.u6ye/iclr_dec*) ;; *) dec_die "unexpected DEC_ROOT=$DEC_ROOT" ;; esac
}

# Environment of the published step-500 generation worker
# (sbatch/u6ye/ode_step500_panel32_worker.sh), minus the deleted python and the
# no-longer-existing runtime/python_packages entry.
dec_generation_env() {
  export PATH="$(dirname "$PY"):$PATH"
  export ARRWM_CODE_ROOT="$CODE"
  export PYTHONPATH="$CODE:$CODE/action-forcing"
  export HF_HOME="$DEC_HF_HOME" TORCH_HOME="$DEC_TORCH_HOME"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export OMP_NUM_THREADS=${DEC_OMP:-8}
  export EVAL_SPAN_MATCH_TRAINING=1
  export WORLD_SIZE=1 RANK=0 LOCAL_RANK=0
  export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1   # never write .pyc into the pinned tree
  unset ODE_ACTION_CFG ODE_EMDHEAD ODE_EMDREMAP ODE_EMDREMAP_ASENS
  unset ODE_FLOW_DET ODE_FLOW_REC ODE_FLOW_SEED ODE_GEXCL ODE_GEXCL_R0
  unset ODE_KLTS_CKPT ODE_KLTS_FIXED ODE_REPNUDGE_ETA ODE_SAMPLER
  unset ODE_SL_KMU ODE_SL_KSTD ODE_STAT_LOCK ODE_VRFM ODE_VRFM_ZDIM
  unset AF_SNAPSHOT_STEPS AF_EVAL_STEPS ODE_ATTN_FRAMES ODE_EMDHEAD_CKPT ODE_SL_CHROMA
}

# Environment of the published metric array (ode_step500_eval_metric_array.sbatch)
# with the deleted /projects/public/u6qf paths replaced.
# usage: dec_scoring_env EVAL_CONFIG MODELS_CSV CACHE_DIR
dec_scoring_env() {
  export PATH="$(dirname "$PY"):$PATH"
  export ARR="$CODE"
  export ARRWM_CODE_ROOT="$CODE"
  export PANEL32_EVAL_CONFIG="$1"
  export FLEET30S_MODELS="$2"
  export PYTHONPATH="$CODE/grids/eval:$CODE/code_release"
  export TORCH_HOME="$DEC_TORCH_HOME" HF_HOME="$DEC_HF_HOME"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export DINO_CHECKPOINT="$DEC_DINO"
  export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
  export XDG_CACHE_HOME="$3/xdg" TORCHINDUCTOR_CACHE_DIR="$3/torchinductor"
  export TRITON_CACHE_DIR="$3/triton" TMPDIR="$3/tmp"
  mkdir -p "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$TMPDIR"
  export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
}

# Copy the immutable hot assets to node-local disk once per job.
# usage: dec_stage_assets DEST [STUDENT_CKPT]
dec_stage_assets() {
  local dest=$1 student=${2:-}
  case "$dest" in /tmp/arrwm_dec_*) ;; *) dec_die "unsafe stage dir $dest" ;; esac
  mkdir -p "$dest/Wan2.1-T2V-1.3B"
  cp "$TEACHER_CKPT" "$dest/causal_lora_step0005000.pt"
  cp "$WAN_SRC/config.json" "$WAN_SRC/diffusion_pytorch_model.safetensors" \
     "$WAN_SRC/Wan2.1_VAE.pth" "$dest/Wan2.1-T2V-1.3B/"
  [ "$(stat -c %s "$dest/causal_lora_step0005000.pt")" -eq "$TEACHER_BYTES" ] || dec_die "teacher copy truncated"
  [ "$(stat -c %s "$dest/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors")" -eq 5676070424 ] || dec_die "Wan DiT copy truncated"
  [ "$(stat -c %s "$dest/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")" -eq 507609880 ] || dec_die "Wan VAE copy truncated"
  if [ -n "$student" ]; then
    cp "$student" "$dest/student.pt"
    [ "$(stat -c %s "$dest/student.pt")" -eq "$(stat -c %s "$student")" ] || dec_die "student copy truncated"
  fi
  touch "$dest/READY"
}

dec_cleanup_stage() {
  local dest=$1
  case "$dest" in
    /tmp/arrwm_dec_*) [ ! -e "$dest" ] || find "$dest" -xdev -depth -delete ;;
    *) echo "refusing to clean unexpected path: $dest" >&2 ;;
  esac
}

# A killed job can leave a renamed .mp4 without its sidecar; the unchanged
# runner refuses to continue past such a pair.  Park them (never delete).
# usage: dec_park_orphans DIR [MIN_AGE_MINUTES]   (age guard for multi-node runs,
# where another node may be between "video renamed" and "sidecar written")
dec_park_orphans() {
  local dir=$1 age=${2:-0} file partner moved=0
  local -a age_filter=()
  [ -d "$dir" ] || return 0
  [ "$age" -gt 0 ] && age_filter=(-mmin "+$age")
  mkdir -p "$dir/_orphans"
  while IFS= read -r file; do
    case "$file" in
      *.mp4.json) partner=${file%.json} ;;
      *.mp4) partner=$file.json ;;
      *) partner= ;;                      # leftover .tmp files of a killed writer
    esac
    if [ -z "$partner" ] || [ ! -s "$partner" ] || [ ! -s "$file" ]; then
      mv "$file" "$dir/_orphans/$(basename "$file").$(date +%s)" && moved=$((moved + 1))
    fi
  done < <(find "$dir" -maxdepth 1 -type f \( -name '*.mp4' -o -name '*.mp4.json' -o -name '.*.tmp.*' \) "${age_filter[@]}" | sort)
  echo "dec_park_orphans dir=$dir min_age_min=$age parked=$moved"
}

# Unix time at which Slurm will kill this job (0 if unknown).
dec_job_end_epoch() {
  local end
  end=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'EndTime=[^ ]*' | head -1 | cut -d= -f2)
  if [ -n "$end" ] && [ "$end" != Unknown ]; then date -d "$end" +%s 2>/dev/null || echo 0; else echo 0; fi
}

dec_count_pairs() {   # number of videos that have a non-empty sidecar
  local dir=$1 n=0 video
  for video in "$dir"/*.mp4; do [ -s "$video" ] && [ -s "$video.json" ] && n=$((n + 1)); done
  echo "$n"
}
