#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-prog
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-13 (user: "show me training and eval videos of run 1 vs run 4 so that I can see where it went wrong"): progression
# grids per held-out ride, run 1 vs run 4 at steps 200/400/600/800 (fixed decode). Analysis only.
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/evalset_dec12_index.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM FFMPEG=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/ffmpeg
O=$A/out/progress_r1_r4; cd $A/code
CUDA_VISIBLE_DEVICES=0 $PY prog_grid.py $O fb-plaza-20240304015256 fb-green-20240319135623 2>&1 | grep -E "grid|rror" &
CUDA_VISIBLE_DEVICES=1 $PY prog_grid.py $O fb-campus-20240315080830 fb-street-20240322202353 2>&1 | grep -E "grid|rror" &
CUDA_VISIBLE_DEVICES=2 $PY prog_grid.py $O ego4d-bristol-05 fb-residential-20240328053605 2>&1 | grep -E "grid|rror" &
CUDA_VISIBLE_DEVICES=3 $PY prog_grid.py $O fb-indoor-20240312072506 sekai-walk-03 2>&1 | grep -E "grid|rror" &
wait; echo "[PROG] ALL DONE"
