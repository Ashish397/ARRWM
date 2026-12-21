#!/bin/bash
#SBATCH --job-name=ode1a-compare
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/u6qf/as1748.u6qf/ARRWM_straggler/_logs/%x_%j.out
#SBATCH --error=/scratch/u6qf/as1748.u6qf/ARRWM_straggler/_logs/%x_%j.err
set -eo pipefail

ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler
ARR=$ROOT/ARRWM
OUT=$ARR/analysis/eval_final/one_action_compare
CFG=$ARR/configs/ar_eval_dmd_student_u6qf.yaml
mkdir -p "$OUT" "$ROOT/_logs"
cd "$ARR"
source "$ROOT/miniforge3/envs/arrwm/bin/activate"
set -u
ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler
ARR=$ROOT/ARRWM
export HF_HOME=$ROOT/frodobots/hf_cache
export TORCH_HOME=$ROOT/torch_home
export PYTHONPATH=$ARR:$ARR/action-forcing
export TMPDIR=/tmp
export ARR_ROOT=$ARR
export FR_ZARR_ROOT=$ROOT/DATA/frodobots_encoded_weunz
export FR_CONFIG=$CFG
export FR_OUT=$OUT
export FR_RUNGS='1000,625,357.142857,208.333333'
export FR_VIDEO=1 FR_CHUNKS=29 FR_NSEEDS=1 FR_FPS=16 FR_SEED_CHUNKS=3 FR_WINDOW=6

declare -a RUNS=(mse_9action mse_1action kl_9action kl_1action)
declare -a CKPTS=(
  "$ARR/logs/ode14e_pilot/run3_flip2_rollmse910k/action_ode_step0000500.pt"
  "$ARR/logs/ode14e_straggler/run_roll10k1a_strict1/action_ode_step0000500.pt"
  "$ARR/logs/ode14e_pilot/run3_flip2_rollkl910k/action_ode_step0000500.pt"
  "$ARR/logs/ode14e_straggler/run_rollkl10k1a_strict1/action_ode_step0000500.pt"
)

run_one() {
  local gpu=$1 run=$2 ckpt=$3
  test -s "$ckpt"
  CUDA_VISIBLE_DEVICES=$gpu FR_RUN=$run FR_CKPT=$ckpt FR_DIRS=F,L \
    python utils/flow_record_ode_student.py >"$ROOT/_logs/ode1a_${run}_${SLURM_JOB_ID}.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu FR_RUN=$run FR_CKPT=$ckpt FR_NOOP=1 FR_DIRS=N \
    python utils/flow_record_ode_student.py >>"$ROOT/_logs/ode1a_${run}_${SLURM_JOB_ID}.log" 2>&1
}

for gpu in 0 1 2 3; do
  run_one "$gpu" "${RUNS[$gpu]}" "${CKPTS[$gpu]}" &
done
wait

FONT=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf
compose_pair() {
  local objective=$1 left=${objective}_9action right=${objective}_1action
  local mc=$OUT/.motion_check
  ffmpeg -y \
    -i "$mc/$left/r06_F_s0.mp4" -i "$mc/$right/r06_F_s0.mp4" \
    -i "$mc/$left/r06_L_s0.mp4" -i "$mc/$right/r06_L_s0.mp4" \
    -i "$mc/$left/r06_N_s0.mp4" -i "$mc/$right/r06_N_s0.mp4" \
    -filter_complex "[0:v]scale=416:240,drawtext=fontfile=$FONT:text='$objective 9-action | F':x=8:y=8:fontsize=20:fontcolor=white:borderw=2[v0];[1:v]scale=416:240,drawtext=fontfile=$FONT:text='$objective 1-action | F':x=8:y=8:fontsize=20:fontcolor=white:borderw=2[v1];[2:v]scale=416:240,drawtext=fontfile=$FONT:text='$objective 9-action | L':x=8:y=8:fontsize=20:fontcolor=white:borderw=2[v2];[3:v]scale=416:240,drawtext=fontfile=$FONT:text='$objective 1-action | L':x=8:y=8:fontsize=20:fontcolor=white:borderw=2[v3];[4:v]scale=416:240,drawtext=fontfile=$FONT:text='$objective 9-action | N':x=8:y=8:fontsize=20:fontcolor=white:borderw=2[v4];[5:v]scale=416:240,drawtext=fontfile=$FONT:text='$objective 1-action | N':x=8:y=8:fontsize=20:fontcolor=white:borderw=2[v5];[v0][v1][v2][v3][v4][v5]xstack=inputs=6:layout=0_0|416_0|0_240|416_240|0_480|416_480[v]" \
    -map '[v]' -t 6 -an -r 16 -c:v libx264 -crf 18 -pix_fmt yuv420p "$OUT/6s_F_L_N_9action_vs_1action_${objective}.mp4"
}
compose_pair mse
compose_pair kl
echo "ODE one-action comparisons complete: $OUT"
