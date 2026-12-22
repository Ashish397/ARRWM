#!/bin/bash
# Score candidate fleets against the frozen six-family Panel32 reference, in
# one allocation (setup -> producers -> phase 1 -> direct relocation ->
# pre-adjudication -> provisional automatic-axis table).  Resumable.
#
#   sbatch dec_score.sbatch                                        # both December arms
#   sbatch --export=ALL,CANDIDATES=teacher_4step,SCORE_TAG=a_only dec_score.sbatch
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-score
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --mem=400G
#SBATCH --time=03:00:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -euo pipefail
source "${DEC_ENV:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env.sh}"
export CANDIDATES=${CANDIDATES:-$ARM_A_ID,$ARM_B_ID}
export SCORE_TAG=${SCORE_TAG:-teacher}
export SCORE_OUT=${SCORE_OUT:-$DEC_ROOT/scoring/$SCORE_TAG}
export SCORE_GPUS="0 1 2 3" GPU_SHARDS=4 CPU_SHARDS=8 SCORE_STREAMS=${SCORE_STREAMS:-2}
[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sort -u | wc -l)" -eq 4 ] || dec_die "need four GPUs"
echo "DEC_SCORE_JOB job=$SLURM_JOB_ID host=$(hostname) candidates=$CANDIDATES out=$SCORE_OUT $(date -Is)"
bash "$DEC_SCRIPTS/dec_score_run.sh"
