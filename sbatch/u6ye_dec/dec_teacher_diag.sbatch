#!/bin/bash
# Arm B diagnosis (NOT part of any chain; submit only if wanted): same panel
# input and same per-chunk noise through
#   native        stream_causal_chain, untouched recorder path
#   native_irope  the same with the Infinity-RoPE patch installed
#   wrapper       generate_ar + TeacherEulerSampler (Arm B)
#   native_48     recorder path at 48 steps (information only)
# Six generated chunks of one context; prints per-chunk latent std and the
# relative difference to native, writes one mp4 per variant plus a side-by-side,
# and a DIAG_RESULT line.  See grids/eval/dec/teacher_native_vs_wrapper.py.
#
#   sbatch dec_teacher_diag.sbatch                       # frodobots-u31, action F
#   sbatch --export=ALL,DIAG_ACTIONS=F,R dec_teacher_diag.sbatch
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-teacher-diag
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=100G
#SBATCH --time=00:15:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -euo pipefail
source "${DEC_ENV:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env.sh}"
OUT=$DEC_ROOT/diag/teacher_native_vs_wrapper_${SLURM_JOB_ID:?run under Slurm}
dec_require_inputs "$DEC_PYDIR/teacher_native_vs_wrapper.py" "$DEC_PYDIR/teacher_panel32_runner.py"
mkdir -p "$OUT"
dec_generation_env
echo "DEC_TEACHER_DIAG_START job=$SLURM_JOB_ID host=$(hostname) out=$OUT $(date -Is)"
CUDA_VISIBLE_DEVICES=0 "$PY" "$DEC_PYDIR/teacher_native_vs_wrapper.py" \
  --panel-manifest "$PANEL" --source-provenance "$SOURCE" --bundle-index "$BUNDLES" \
  --teacher-checkpoint "$TEACHER_CKPT" --config "$GEN_CONFIG" --wan-model-root "$RT" \
  --output "$OUT" --context "${DIAG_CONTEXT:-frodobots-u31}" --actions "${DIAG_ACTIONS:-F}" \
  --chunks "${DIAG_CHUNKS:-6}" --steps 20 --extra-native-steps "${DIAG_EXTRA_STEPS:-48}" \
  2>&1 | grep -v "utils.eval_causal_AR \[AR\]"
echo "DEC_TEACHER_DIAG_DONE $(date -Is)"
