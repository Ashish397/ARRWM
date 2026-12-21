#!/bin/bash
#SBATCH --job-name=stat-multidir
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
OUT=$ARR/analysis/eval_final/stationary_multidir
cd "$ARR"
source "$ROOT/miniforge3/envs/arrwm/bin/activate"
set -u
ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler
ARR=$ROOT/ARRWM
export HF_HOME=$ROOT/frodobots/hf_cache TORCH_HOME=$ROOT/torch_home TMPDIR=/tmp
export PYTHONPATH=$ARR:$ARR/action-forcing ARR_ROOT=$ARR
export FR_ZARR_ROOT=$ROOT/DATA/frodobots_encoded_weunz
export FR_RUN=$EVAL_RUN FR_CKPT=$EVAL_CKPT
export FR_CONFIG=$ARR/configs/ar_eval_dmd_student_u6qf.yaml
export FR_OUT=$OUT FR_RUNGS='1000,625,357.142857,208.333333'
export FR_VIDEO=1 FR_CHUNKS=15 FR_NSEEDS=1 FR_FPS=16 FR_SEED_CHUNKS=3 FR_WINDOW=6
python utils/flow_record_ode_student.py

MC=$OUT/.motion_check/$EVAL_RUN
FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
inputs=() filter=''
dirs=(F FR R BR B BL L FL)
layout='0_0|416_0|832_0|1248_0|0_240|416_240|832_240|1248_240'
for i in "${!dirs[@]}"; do
  d=${dirs[$i]}
  inputs+=( -i "$MC/r06_${d}_s0.mp4" )
  filter+="[$i:v]scale=416:240,drawtext=fontfile=$FONT:text='$d':x=8:y=8:fontsize=22:fontcolor=white:borderw=2[v$i];"
done
filter+='[v0][v1][v2][v3][v4][v5][v6][v7]xstack=inputs=8:layout='"$layout"'[v]'
ffmpeg -y "${inputs[@]}" -filter_complex "$filter" -map '[v]' -an -r 16 \
  -c:v libx264 -crf 18 -pix_fmt yuv420p "$OUT/${EVAL_RUN}_8dir_15chunks.mp4"
echo "stationary multi-direction render complete: $OUT/${EVAL_RUN}_8dir_15chunks.mp4"
