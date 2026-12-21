#!/bin/bash
# Runs ONCE on an salloc'd allocation and fans out with srun torchrun.
# Same rendezvous/NCCL recipe as the reference 10K-campaign sbatch files.
ARM="$1"
[ -n "$ARM" ] || { echo "usage: run8node_1action.sh <arm>"; exit 1; }
ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 16000))
export NCCL_CROSS_NIC=1 NCCL_SOCKET_IFNAME=hsn OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$ROOT/miniforge3/envs/arrwm/bin:$PATH"
export LAUNCHER="srun $ROOT/miniforge3/envs/arrwm/bin/python -m torch.distributed.run --nnodes=$SLURM_NNODES --nproc_per_node=${NPROC:-4} --rdzv_id=$SLURM_JOB_ID --rdzv_backend=c10d --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT}"
export TOTAL_STEPS=${TOTAL_STEPS:-500}
export SAVE_EVERY=${SAVE_EVERY:-100}

echo "=== ARM=$ARM nodes=$SLURM_NNODES ($SLURM_JOB_NODELIST) world=$((SLURM_NNODES*4)) start $(date +%T) ==="
ARM="$ARM" bash "$ROOT/ARRWM/sbatch/train_straggler_1action.sh"
echo "=== ARM=$ARM finished rc=$? $(date +%T) ==="
