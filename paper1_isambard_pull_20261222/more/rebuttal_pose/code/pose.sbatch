#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --output=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose/logs/%x_%j.log
# Usage: sbatch --job-name=rb-pose-XXX --time=HH:MM:SS pose.sbatch "LIST1.csv LIST2.csv" "est1 est2 ..." DEADLINE_MIN
# Lists run in order (outer), estimators inner; a list file is read only when its turn comes.
# One worker per GPU; each worker runs the estimators in order on its shard (list is interleaved across models),
# and stops starting new videos DEADLINE_MIN minutes after job start, so the job always self-terminates.
set -u
R=/projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose
LISTS=$1; ESTS=$2; DMIN=$3
source $R/venv/bin/activate
export HF_HOME=$R/hf HF_HUB_OFFLINE=1 TORCH_HOME=$R/torch_home PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export PYTHONPATH=$R/sysconf
DEADLINE=$(( $(date +%s) + DMIN * 60 ))
echo "START $(date) host=$(hostname) lists=$LISTS ests=$ESTS deadline=$(date -d @$DEADLINE)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv
for g in 0 1 2 3; do
  (
    for L in $LISTS; do for e in $ESTS; do
      [ -f $L ] || { echo "gpu$g skip missing $L"; continue; }
      CUDA_VISIBLE_DEVICES=$g python $R/code/pose_run.py --est $e --list $L --shard $g --nshard 4 --deadline $DEADLINE \
        >> $R/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_${e}_g$g.log 2>&1
      echo "gpu$g $e $(basename $L) exit=$? $(date)"
    done; done
  ) &
done
wait
echo "DONE $(date)"
for e in $ESTS; do echo "$e: $(ls $R/out/raw/$e 2>/dev/null | wc -l) npz"; done
