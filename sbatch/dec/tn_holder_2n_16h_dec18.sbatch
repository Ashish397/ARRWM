#!/bin/bash
# Dec-18 2-node HOLDER, 16 h, for the ICML ablation set (user 2026-12-18: five 2-node 16-h holders). Idle exit 90000 s = longer than the time limit, so it never releases its nodes by itself.
# One queue wait for several runs. Adapted from the August holder (sbatch/hold_nodes_4node_16h.sbatch): a batch job
# owned by slurmctld that runs command files AS the batch job (no agent-side process is load-bearing).
#
# Queue: $TN_CAMP/holder_q/<jobid>/NN_<name>.sh, run in lexical order, one at a time. Pre-seed it at submit time by
# writing files to $TN_CAMP/holder_q/pending/ ; the holder moves them into its own queue on start.
# Node-hour guard: the holder EXITS (releasing the nodes) after IDLE_EXIT seconds with an empty queue.
# Each command is a normal launcher (e.g. tn_roll_branch_dec05.sbatch) run with this job's SLURM env, so its
# srun steps land on these 4 nodes and its own checkpoint watcher stops only its own step.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=abl-hold
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=16:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out

set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_explore_env.sh
cd "$DMD_CODE"
J=$SLURM_JOB_ID
IDLE_EXIT=${IDLE_EXIT:-90000}
Q=$TN_CAMP/holder_q/$J
mkdir -p "$Q" "$TN_CAMP/holder_q/pending" "$TN_CAMP/holder_q/done"
say() { echo "[TN-HOLD $(date -u +%FT%TZ) j$J] $*"; }
say "HOLDER up on ${SLURM_JOB_NODELIST:-?} nodes=${SLURM_NNODES:-?}; queue $Q ; idle exit ${IDLE_EXIT}s"
for f in "$TN_CAMP"/holder_q/pending/*.sh; do [ -e "$f" ] && mv "$f" "$Q/" && say "claimed $(basename "$f")"; done
idle=0
while :; do
  next=$(ls "$Q"/*.sh 2>/dev/null | sort | head -n 1)
  if [ -z "$next" ]; then
    for f in "$TN_CAMP"/holder_q/pending/*.sh; do [ -e "$f" ] && mv "$f" "$Q/" && say "claimed $(basename "$f")"; done
    next=$(ls "$Q"/*.sh 2>/dev/null | sort | head -n 1)
  fi
  if [ -z "$next" ]; then
    idle=$((idle + 30))
    [ $((idle % 300)) -eq 0 ] && say "idle ${idle}s"
    if [ "$idle" -ge "$IDLE_EXIT" ]; then say "queue empty for ${idle}s: releasing the nodes"; exit 0; fi
    sleep 30; continue
  fi
  idle=0
  name=$(basename "$next" .sh)
  # Deadline guard (clean-dreamer-44 harness practice): a command file may declare "# NEED=<minutes>"; if less
  # allocation time is left, do not start it (a half-finished branch wastes its node-hours). Requeue it to pending.
  need=$(sed -n 's/^# NEED=\([0-9]*\).*/\1/p' "$next" | head -n 1)
  end_ts=$(date -d "$(squeue -h -j "$J" -o %e)" +%s 2>/dev/null || echo 0)
  left=$(( (end_ts - $(date +%s)) / 60 ))
  if [ -n "$need" ] && [ "$end_ts" -gt 0 ] && [ "$left" -lt "$need" ]; then
    say "HOLD $name: needs ${need} min, ${left} min left; returning it to pending"
    mv "$next" "$TN_CAMP/holder_q/pending/"; continue
  fi
  run=$Q/.running_$name.sh; mv "$next" "$run"
  say "RUN $name:"; cat "$run"
  say "draining GPUs"; dmd_drain_gpus || say "drain not confirmed; launcher retry covers a leftover"
  bash "$run"; rc=$?
  say "END $name rc=$rc"
  mv "$run" "$TN_CAMP/holder_q/done/${J}_${name}.rc${rc}.sh"
done
