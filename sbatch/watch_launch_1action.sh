#!/bin/bash
# Launch one ODE arm into an already-submitted interactive holder as soon as
# Slurm starts it.  The holder itself remains alive if this child step fails,
# allowing the corrected command to be launched again without requeueing.
set -euo pipefail

HOLDER_JOB_ID="$1"
ARM="$2"
ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler
PY="$ROOT/miniforge3/envs/arrwm/bin/python"

while :; do
  state=$(squeue -h -j "$HOLDER_JOB_ID" -o %T 2>/dev/null || true)
  case "$state" in
    RUNNING) break ;;
    PENDING|CONFIGURING) sleep 15 ;;
    "") echo "holder $HOLDER_JOB_ID disappeared before launch" >&2; exit 1 ;;
    *) echo "holder $HOLDER_JOB_ID entered state $state" >&2; exit 1 ;;
  esac
done

nodelist=$(squeue -h -j "$HOLDER_JOB_ID" -o %N)
master=$(scontrol show hostnames "$nodelist" | head -n1)
nodes=$(scontrol show job -o "$HOLDER_JOB_ID" | sed -n 's/.* NumNodes=\([0-9][0-9]*\).*/\1/p')
port=$((29500 + HOLDER_JOB_ID % 16000))

export MASTER_ADDR="$master" MASTER_PORT="$port"
export SLURM_NNODES="$nodes" SLURM_JOB_NODELIST="$nodelist" SLURM_JOB_ID="$HOLDER_JOB_ID"
export TOTAL_STEPS=500 SAVE_EVERY=100
export LAUNCHER="srun --overlap --jobid=$HOLDER_JOB_ID $PY -m torch.distributed.run --nnodes=$nodes --nproc_per_node=4 --rdzv_id=$HOLDER_JOB_ID --rdzv_backend=c10d --rdzv_endpoint=$master:$port"

echo "launching $ARM in holder $HOLDER_JOB_ID nodes=$nodes nodelist=$nodelist at $(date -u +%FT%TZ)"
ARM="$ARM" bash "$ROOT/ARRWM/sbatch/train_straggler_1action.sh"
