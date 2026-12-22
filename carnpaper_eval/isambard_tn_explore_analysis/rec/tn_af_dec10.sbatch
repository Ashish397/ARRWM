#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-actfollow
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
# Dec-10 action-following score on the random-segment eval (+ the constant-F step-800 eval as a sign check).
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM OMP_NUM_THREADS=8 TMPDIR=/tmp
mkdir -p $A/out/af; cd $A/rec
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af/af_g$g.csv $g 4 rs800_cg1a51g4 rs800_cg1a41c4 rs_paper_s1000 roll800_cg1a51g4 2>&1 | grep -v Warn &
done; wait
$PY af_summary.py 2>&1 | tee $A/out/af/summary.txt
echo "[AF] ALL DONE"
