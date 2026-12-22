#!/bin/bash
# Fallback training: ONE arm across the 8 nodes of a single allocation.
# Post to $TF_CTRL/command.sh in the ctrl8 dir (the 8-node holders' own).
#
# Unlike cmd_train.sh there is no cross-allocation rendezvous: srun launches
# torchrun on all 8 nodes of THIS job, exactly as sbatch/train_arm10k.sbatch
# does for the shipped arms. Same 32 ranks, same global batch of 32.
set -uo pipefail
HERE=${TF_SCRIPTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
unset TF_FBOTS TF_ZARR_ROOT TF_ZARR_SRC TF_MOTION_ROOT TF_CAPTION_ROOT \
      TF_POOL TF_MANIFEST TF_SS_VAE TF_LMDB_OUT TF_TRAIN_OUT TF_CODE TF_ROOT \
      TF_PY TF_CTRL TF_RUN TF_LOG TF_BATCH TF_NSHARDS TF_TRAIN_NODES TF_HF_HOME TF_TORCH_HOME
source "$HERE/tf_env.sh" || { echo "FATAL: cannot source tf_env.sh"; exit 1; }
tf_offline_env
cd "$TF_CODE"
mkdir -p "$TF_TRAIN_OUT" "$TF_CTRL/claims" "$TF_LOG"

# One arm per allocation, claimed atomically so two holders take one arm each.
ARM=""
for a in tf10k tfkl10k; do
  [ -f "$TF_CTRL/claims/train_$a.done" ] && continue
  if mkdir "$TF_CTRL/claims/train_$a" 2>/dev/null; then ARM=$a; break; fi
done
[ -z "$ARM" ] && { echo "both arms claimed on this fleet; idling"; exit 0; }
echo "[train8] $ARM on $SLURM_NNODES nodes ($SLURM_JOB_NODELIST) at $(date -Is)"

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((29600 + SLURM_JOB_ID % 300))
export NCCL_CROSS_NIC=1 NCCL_SOCKET_IFNAME=hsn
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$TF_CODE:$TF_CODE/action-forcing"
export AF_SNAPSHOT_STEPS="0,15,18,19,-1" AF_EVAL_STEPS=20
export TOTAL_STEPS=500 SAVE_EVERY=100
export TF_LMDB_ROOT="$TF_LMDB_OUT"
export TF_TRAIN_OUT="${TF_TRAIN_OUT}8"        # separate output: never clobber the primary run
export TF_RUN_TAG="${TF_RUN_TAG:-_n8}"        # distinct run name vs the primary fleet
export TF_SEED="${TF_SEED:-0}"                # SAME seed as the primary run
export LAUNCHER="srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=${TF_GPUS_PER_NODE} \
  --rdzv_id=$SLURM_JOB_ID --rdzv_backend=c10d --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT}"

bash "$TF_CODE/sbatch/tf_arm_driver.sh" "$ARM" >>"$TF_LOG/train8_${ARM}.log" 2>&1
rc=$?
echo "[train8] $ARM exited rc=$rc"
[ $rc -eq 0 ] && touch "$TF_CTRL/claims/train_${ARM}.done" \
              || rmdir "$TF_CTRL/claims/train_$ARM" 2>/dev/null
exit $rc
