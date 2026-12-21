#!/bin/bash
# ODE SAMPLED-ACTION BASELINE (u6qf straggler project).
#
# Identical recipe to the 2026-08-16 10K campaign arms roll10k / rollkl10k
# EXCEPT the direction axis. Those two arms never set alldir_batches, so the
# driver's default block silently added `alldir_batches=true` + ODE_ALLDIR=1,
# giving grouped batches of all 9 directions per context. Here we turn that
# off and sample ONE action uniformly from all nine trajectories per context.
#
# Requires native single-branch rollout support. Dataset-level sampling alone
# is insufficient because the normal rollout path executes clean+CF branches.
set -x
ROOT=/scratch/u6qf/as1748.u6qf/ARRWM_straggler
cd "$ROOT/ARRWM" || exit 1
PY="$ROOT/miniforge3/envs/arrwm/bin/python"

export HF_HOME="$ROOT/frodobots/hf_cache"
# torch.hub cache (cotracker/dinov2/pyiqa). ensure_motion_pipeline()
# runs unconditionally at trainer init and calls torch.hub.load, which
# hits the network on a cache miss -- compute nodes have no egress.
export TORCH_HOME="$ROOT/torch_home"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# The cached LMDB chunk files store the ABSOLUTE zarr path from the u6ex
# project the pool was built in. Rewriting them would mean re-serialising
# the trajectory tensors, so we remap at read time instead.
export ARRWM_ZARR_REMAP="/projects/u6ex/fbots/frodobots_encoded_weunz=/scratch/u6qf/as1748.u6qf/ARRWM_straggler/DATA/frodobots_encoded_weunz;/projects/u6ex/fbots/frodobots_encoded_weu_holdout=/scratch/u6qf/as1748.u6qf/ARRWM_straggler/DATA/frodobots_encoded_weu_holdout"
export ARRWM_ZARR_SEARCH_PATH="/scratch/u6qf/as1748.u6qf/ARRWM_straggler/DATA/frodobots_encoded_weunz:/scratch/u6qf/as1748.u6qf/ARRWM_straggler/DATA/frodobots_encoded_weu_holdout"
export PYTHONPATH="$PWD:$PWD/action-forcing"
export TMPDIR=/tmp
export AF_SNAPSHOT_STEPS="0,15,18,19,-1" AF_EVAL_STEPS=20
export WANDB_MODE="${WANDB_MODE:-offline}"

case "$ARM" in
  roll10k1a)   EXTRA="ode_rollout=true ode_rollout_commit=teacher keep_last_ckpts=99";;                            # MSE base
  rollkl10k1a) EXTRA="ode_rollout=true ode_rollout_commit=teacher ode_loss_type=kl_local keep_last_ckpts=99";;     # KL base
  *) echo "bad ARM=$ARM"; exit 1;;
esac

# --- THE BASELINE AXIS -------------------------------------------------
# alldir_batches=false -> plain shuffled DataLoader (batch = batch_size per
# rank), NOT the grouped fan. ode_curriculum MUST be false: the trainer
# raises "ode_curriculum=true requires alldir_batches=true".
EXTRA="$EXTRA alldir_batches=false ode_curriculum=false ode_rollout_single_branch=true"
export ODE_ROLLOUT=1 ODE_ONE_ACTION=1
unset ODE_RANDOM_CF
unset ODE_ALLDIR ODE_ALLDIR_PAD8

DATAV=dir8n_10k
TS=${TOTAL_STEPS:-500}
RUN_SUFFIX=${RUN_SUFFIX:-}
LOGDIR=logs/ode14e_straggler/run_${ARM}_strict1${RUN_SUFFIX:+_${RUN_SUFFIX}}
mkdir -p "$LOGDIR" logs

# eval_interval defaults ABOVE total_steps: the in-loop Madrid eval pulls
# cotracker/pyiqa weights over the network and would abort the run at the
# very last step. Checkpoints come from save_interval, which is what we want.
${LAUNCHER:-$PY} action-forcing/train.py \
  --config configs/action_ode_distill_F.yaml \
  chunked_lmdb=true ode_chunked_supervision=true \
  cd_teacher_loss_enabled=false cd_student_loss_enabled=false \
  $EXTRA \
  clean_root="$ROOT/DATA/frodobots_lmdb/v14e_pilot_${DATAV}" \
  cf_root="$ROOT/DATA/frodobots_lmdb/v14e_pilot_${DATAV}" \
  caption_root="$ROOT/DATA/frodobots_captions/train" \
  madrid_chain_encoded_root="$ROOT/DATA/frodobots_encoded_weunz" \
  madrid_chain_motion_root="$ROOT/DATA/frodobots_motion" \
  clean_only=false require_cf=false lambda_cf=1.0 \
  random_steps="[0,15,18,19]" eval_inference_steps=20 \
  generator_ckpt="$ROOT/ARRWM/logs/v14e_pca8_raw/causal_lora_step0005000.pt" \
  total_steps=$TS save_interval="${SAVE_EVERY:-100}" eval_interval="${EVAL_EVERY:-999999}" \
  ckpt_skip_optimizer=true ckpt_local_stage=true \
  logdir="$LOGDIR" config_name="straggler_${ARM}_strict1${RUN_SUFFIX:+_${RUN_SUFFIX}}" wandb_name="straggler_${ARM}_strict1${RUN_SUFFIX:+_${RUN_SUFFIX}}"
rc=$?
echo "TRAIN_RC=$rc ARM=$ARM $(date +%T)"
exit $rc
