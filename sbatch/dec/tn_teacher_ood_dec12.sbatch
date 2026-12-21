#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-teachood
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-12 (user): the Action Forcing teacher (v14e step 5000, 20-step Euler, paper-1 recording path) on Wuhan / Manila
# contexts (outside its weunz training data) and weunz controls; real footage | teacher side by side, recorded commands.
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots FFMPEG=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/ffmpeg
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /scratch/u6ye/as1748.u6ye/ARRWM
for g in 0 1 2 3; do
  ( CUDA_VISIBLE_DEVICES=$g $PY $A/code/teacher_clips.py $A/out/teacher_ood/contexts.json $A/out/teacher_ood $g 4 2>&1 \
      | grep --line-buffered -E "^\[teacher\]|Error|Traceback|error" | sed -u "s/^/[g$g] /" ) &
done; wait
echo "[TN-TEACHOOD $(date -u +%FT%TZ)] ALL DONE mp4=$(ls $A/out/teacher_ood/*.mp4 2>/dev/null | wc -l)"
