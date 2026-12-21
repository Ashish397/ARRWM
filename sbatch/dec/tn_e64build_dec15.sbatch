#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-e64build
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=1
#SBATCH --time=00:40:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-15 eval-64 step 2 (1 GPU): seed bundles + real 60-s footage of the 76 candidate windows for the face check.
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
cd $A/code
$PY build_eval64.py $A/bundles/eval64_candidates_dec15.json $A/out/eval64_dec15 2>&1 | grep -v -i warn
