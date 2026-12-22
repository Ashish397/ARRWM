#!/bin/bash
# Single source of truth for the TF-ODE ablation on the cluster.
# IF THE PROJECT CODE IS NOT u6ye, THIS IS THE ONLY FILE TO EDIT.
# Every other script sources this one.
: "${TF_PROJECT:=u6ye}"                       # <-- project/account code
: "${TF_ACCOUNT:=brics.${TF_PROJECT}}"
: "${TF_PARTITION:=workq}"

# Roots. ode14e_straggler is where the step-500 ODE work already lives on u6ye
# (see sbatch/u6ye/ode_step500_*.sbatch).
: "${TF_ROOT:=/projects/${TF_PROJECT}/u6qf/ode14e_straggler}"
: "${TF_CODE:=${TF_ROOT}/runtime/ARRWM}"
: "${TF_PY:=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python}"

# Control plane: holders poll here. Swapping command.sh switches what every
# held node is doing, with no requeue.
# TF_CTRL_NAME lets a second fleet (e.g. the 8-node fallback holders) poll its
# own control dir, so posting work to one fleet never drives the other.
: "${TF_CTRL_NAME:=ctrl}"
: "${TF_CTRL:=${TF_ROOT}/tf_ablation/${TF_CTRL_NAME}}"
: "${TF_RUN:=${TF_ROOT}/tf_ablation/run}"
: "${TF_LOG:=${TF_ROOT}/tf_ablation/logs}"

# Inputs the recording needs. THE CORPUS IS ALREADY ON u6ye under
# /projects/u6ye/fbots -- the teacher config's /projects/u6ex/... paths are
# stale and must be overridden at runtime, which is what these are for.
: "${TF_TEACHER_CKPT:=${TF_ROOT}/runtime/causal_lora_step0005000.pt}"
: "${TF_TEACHER_CFG:=${TF_CODE}/configs/causal_lora_diffusion_teacher_v14e.yaml}"
: "${TF_FBOTS:=/projects/u6ye/fbots}"
: "${TF_MANIFEST:=${TF_ROOT}/tf_ablation/assets/.ride_manifest.pt}"
# u6ye-pathed pool. The shipped JSON stores ABSOLUTE /projects/u6ex/... zarr
# paths; the trainer matches windows to manifest rides by raw string, so the
# original yields "0 usable windows (not in train split)" here.
: "${TF_POOL:=${TF_CODE}/paper_assets/v14e_train_windows_10k_u6ye.json}"
: "${TF_MOTION_ROOT:=${TF_FBOTS}/frodobots_motion}"
: "${TF_CAPTION_ROOT:=${TF_FBOTS}/frodobots_captions/train}"

# Outputs.
: "${TF_LMDB_OUT:=${TF_ROOT}/tf_ablation/lmdb/v14e_pilot_dir8n_10k_tf}"
: "${TF_TRAIN_OUT:=${TF_ROOT}/tf_ablation/train}"

# Recording knobs. TF_BATCH is bounded by KV-cache memory (~7.8 GB/variant on
# the 1.3B teacher); raise only after checking free VRAM on the node.
: "${TF_BATCH:=3}"
: "${TF_NSHARDS:=1024}"                       # window shards; >> total GPUs so
                                              # one slow shard cannot idle a fleet
: "${TF_GPUS_PER_NODE:=4}"

# MATCHEDNESS, not a performance knob. roll10k/rollkl10k trained at 8 nodes x
# 4 GPUs = 32 ranks. The curriculum bin-packs each 8-direction fan across
# `world`, so at world=4 every step would see only 4 of the 8 directions and
# the effective batch would be 8x smaller at the same 500 steps. Training at
# any other world size makes the comparison unfair, not merely slower.
: "${TF_TRAIN_NODES:=8}"

# TF_SCRIPTS is load-bearing: the holder snapshots command.sh into $TF_RUN and
# runs it from there, so a command file cannot find tf_env.sh by its own path.
: "${TF_SCRIPTS:=/projects/${TF_PROJECT}/u6qf/ode14e_straggler/runtime/ARRWM/sbatch/u6ye}"

# Offline + scratch. Compute nodes have no egress: any hub touch hangs then
# fails, and 128 processes into a default $HOME/.cache is a metadata hot spot.
# Pre-populated shared caches: the trainer loads cotracker through torch.hub
# at construction and compute nodes have no egress, so an empty TORCH_HOME is
# a hard failure rather than a slow path.
: "${TF_HF_HOME:=${TF_ROOT}/runtime/hf_cache}"
: "${TF_TORCH_HOME:=/projects/public/u6qf/u6qf_xfer/torch_home}"
# The recorded .pt files store ABSOLUTE u6ex zarr paths. remap_zarr_path is a
# no-op unless these are set, so without them every read looks for
# /projects/u6ex/... on a cluster that has no such path. Set TF_ZARR_ROOT to
# wherever the corpus actually lands.
: "${TF_ZARR_ROOT:=${TF_FBOTS}/frodobots_encoded_weunz}"
: "${TF_ZARR_SRC:=/projects/u6ex/fbots/frodobots_encoded_weunz}"
tf_offline_env() {
  export ARRWM_ZARR_REMAP="${TF_ZARR_SRC}=${TF_ZARR_ROOT}"
  export ARRWM_ZARR_SEARCH_PATH="${TF_ZARR_ROOT}"
  export HF_HOME="$TF_HF_HOME" TORCH_HOME="$TF_TORCH_HOME" TMPDIR=/tmp
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
  export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
  export PATH="$(dirname "$TF_PY"):$PATH"
}

: "${TF_SS_VAE:=${TF_CODE}/action_query/checkpoints/ss_vae_8free.pt}"
export TF_CTRL_NAME
export TF_SCRIPTS TF_HF_HOME TF_TORCH_HOME TF_ZARR_ROOT TF_ZARR_SRC TF_FBOTS TF_SS_VAE
export TF_PROJECT TF_ACCOUNT TF_PARTITION TF_ROOT TF_CODE TF_PY TF_CTRL TF_RUN \
       TF_LOG TF_TEACHER_CKPT TF_TEACHER_CFG TF_MANIFEST TF_POOL TF_MOTION_ROOT \
       TF_LMDB_OUT TF_TRAIN_OUT TF_BATCH TF_NSHARDS TF_GPUS_PER_NODE \
       TF_CAPTION_ROOT TF_TRAIN_NODES
