#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-decfix
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-13 decode fix (user: stop making the decoder artefact): verify decode_video vs cold start on real rides, then re-render
# the step-400 run-4 comparison videos with the fixed multi_video.py (true-context warm-up, commands burned in).
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/evalset_dec12_index.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
cd $A/code
CUDA_VISIBLE_DEVICES=0 $PY check_decode.py 2>&1 | grep -v -i warn
O=$A/out/vid_esr4_s400_fixed; mkdir -p $O; g=0
for c in fb-plaza-20240304015256 fb-campus-20240315080830 ego4d-bristol-05 fb-indoor-20240312072506; do
  ( CUDA_VISIBLE_DEVICES=$g $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --randseg-seed 0 --out $O/esr4_s400_$c.mp4 \
      --pt $A/out/long/es_init/${c}_RANDSEG_s0_long.pt $A/out/long/es_r1_s400/${c}_RANDSEG_s0_long.pt $A/out/long/es_r4_s400/${c}_RANDSEG_s0_long.pt \
      --labels "KL ODE start" "Run 1 step 400" "Run 4 step 400" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1))
done; wait
echo "[DECFIX] ALL DONE"
