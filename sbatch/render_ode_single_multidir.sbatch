#!/bin/bash
#SBATCH --job-name=ode-single-video
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gpus-per-node=1
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/u6qf/as1748.u6qf/ARRWM_straggler/_logs/%x_%j.out
#SBATCH --error=/scratch/u6qf/as1748.u6qf/ARRWM_straggler/_logs/%x_%j.err
set -eo pipefail
: "${EVAL_RUN:?export EVAL_RUN}"
: "${EVAL_CKPT:?export EVAL_CKPT}"
ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler
ARR=$ROOT/ARRWM
OUT=$ARR/analysis/eval_final/one_action_compare
cd "$ARR"
source "$ROOT/miniforge3/envs/arrwm/bin/activate"
set -u
ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler
ARR=$ROOT/ARRWM
export HF_HOME=$ROOT/frodobots/hf_cache TORCH_HOME=$ROOT/torch_home TMPDIR=/tmp
export PYTHONPATH=$ARR:$ARR/action-forcing ARR_ROOT=$ARR
export FR_ZARR_ROOT=$ROOT/DATA/frodobots_encoded_weunz
export FR_CONFIG=$ARR/configs/ar_eval_dmd_student_u6qf.yaml
export FR_OUT=$OUT FR_RUNGS='1000,625,357.142857,208.333333'
export FR_VIDEO=1 FR_CHUNKS=29 FR_NSEEDS=1 FR_FPS=16 FR_SEED_CHUNKS=3 FR_WINDOW=6
CUDA_VISIBLE_DEVICES=0 FR_RUN=$EVAL_RUN FR_CKPT=$EVAL_CKPT FR_DIRS=F,L \
  python utils/flow_record_ode_student.py
CUDA_VISIBLE_DEVICES=0 FR_RUN=$EVAL_RUN FR_CKPT=$EVAL_CKPT FR_NOOP=1 FR_DIRS=N \
  python utils/flow_record_ode_student.py
echo "single ODE F/L/N render complete: $OUT/.motion_check/$EVAL_RUN"
