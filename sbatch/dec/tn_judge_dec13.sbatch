#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-judge
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-13 (user: "Investigate why run 4 did not work, was it dino?"): score late eval frames with run 4's DINO judge and run 1's
# VGG judge + frozen-feature collapse / scene-keeping. Analysis only (no training).
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/evalset_dec12_index.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TORCH_HOME=/scratch/u6ye/as1748.u6ye/torch_home
O=$A/out/judge_r4; cd $A/code
$PY judge_frames.py extract $O 2>&1 | grep -v -i warn
CUDA_VISIBLE_DEVICES=0 $PY judge_frames.py score $O real es_init 2>&1 | grep -E "judge|Error|Traceback|rror" &
CUDA_VISIBLE_DEVICES=1 $PY judge_frames.py score $O es_r1_s800 2>&1 | grep -E "judge|Error|Traceback|rror" &
CUDA_VISIBLE_DEVICES=2 $PY judge_frames.py score $O es_r4_s800 2>&1 | grep -E "judge|Error|Traceback|rror" &
CUDA_VISIBLE_DEVICES=3 $PY judge_frames.py score $O es_r1_s600 es_r4_s600 2>&1 | grep -E "judge|Error|Traceback|rror" &
wait
$PY judge_summary.py $O es_init es_r1_s600 es_r4_s600 es_r1_s800 es_r4_s800 real 2>&1 | grep -v -i warn
echo "[JUDGE] ALL DONE"
