#!/bin/bash
# Interactive holder with an automatic strict-one-action smoke and launch.
# If either child fails the allocation stays alive, so a corrected child can
# be injected with srun --overlap --jobid=$SLURM_JOB_ID without requeueing.
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=04:00:00

set -u
: "${ARM:?submit with --export=ALL,ARM=roll10k1a|rollkl10k1a}"
ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler
START=$SECONDS

echo "HOLD READY jobid=$SLURM_JOB_ID arm=$ARM nodes=$SLURM_NNODES nodelist=$SLURM_JOB_NODELIST"
echo "STRICT1 smoke started $(date -u +%FT%TZ)"
TOTAL_STEPS=2 SAVE_EVERY=999999 RUN_SUFFIX=smoke \
  bash "$ROOT/ARRWM/sbatch/run8node_1action.sh" "$ARM"
smoke_rc=$?
echo "STRICT1 smoke rc=$smoke_rc finished $(date -u +%FT%TZ)"

if [ "$smoke_rc" -eq 0 ]; then
  echo "STRICT1 production started $(date -u +%FT%TZ)"
  TOTAL_STEPS=500 SAVE_EVERY=100 RUN_SUFFIX= \
    bash "$ROOT/ARRWM/sbatch/run8node_1action.sh" "$ARM"
  train_rc=$?
  echo "STRICT1 production rc=$train_rc finished $(date -u +%FT%TZ)"
else
  train_rc=skip
fi

# Keep the holder alive after a child failure/success, leaving five minutes
# before Slurm's hard limit for orderly exit.
remaining=$((4 * 3600 - 300 - (SECONDS - START)))
if [ "$remaining" -gt 0 ]; then
  echo "HOLD IDLE smoke_rc=$smoke_rc train_rc=$train_rc remaining=${remaining}s"
  sleep "$remaining"
fi
