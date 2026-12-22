#!/bin/bash
# Teacher-forced ODE arm driver (docs/ODE_ablation_plan.md).
#
# A path-parameterised mirror of sbatch/train_flip2_arms_cde.sh for the two TF
# control arms. It exists as a separate file only because that driver hardcodes
# the u6ex tree; every FLAG here is deliberately identical to the roll10k /
# rollkl10k arms so that the comparison isolates the treatment:
#
#   treatment  : GT-context + GT-action LMDB + NO ode_rollout (packed student)
#   held fixed : window pool, single-branch supervision, curriculum off,
#                random_steps, eval steps, teacher init, 500 steps, save every 100
#
# SUPERVISION COVERAGE, matched to the chain. A rollout sample supervises 6
# generated chunks x 4 rungs = 24 (chunk, rung) terms. The packed path carries
# one chunk at one sampled rung per item, so the dataset emits 6 chunks x
# ODE_TF_RUNG_REPEAT=4 draws = 24 items per window. minWM instead supervises
# every block in ONE pass at a single uniform rung
# (third_party/minWM/Wan21/model/ode_regression.py: uniform_timestep=True,
# mask = timestep != 0) -- that geometry is unavailable here because our chained
# LMDB tiles identical context across snapshot slots, so labelling context
# frames with noisy rungs teaches an identity shortcut (see the pilot-collapse
# note in af_model/ode_regression.py). Emitting the grid as separate items
# reaches the same coverage at 24x the step count per window.
#
# eval_interval=999999 mirrors the shipped straggler runs exactly, and is
# load-bearing here for a second reason. These are the FIRST
# non-rollout arms in this campaign: _run_eval_once short-circuits only when
# model.ode_rollout is set, so roll10k/rollkl10k never exercised the eval path.
# It would run here, it pulls dead u6ex madrid paths plus torch.hub cotracker
# and a live wandb run, and _run_eval_with_barriers RAISES on the second
# failure -- before the save_interval block. That would destroy the step-500
# checkpoint, which is the only artifact this whole run exists to produce.
#
# Usage: TF_LMDB_ROOT=... bash sbatch/tf_arm_driver.sh <tf10k|tfkl10k>
set -uo pipefail
ARM=${1:?usage: tf_arm_driver.sh <tf10k|tfkl10k>}
CODE=${TF_CODE:-$PWD}
TS=${TOTAL_STEPS:-500}
OUT=${TF_TRAIN_OUT:-$CODE/logs/ode14e_tf}
LMDB=${TF_LMDB_ROOT:?TF_LMDB_ROOT must point at the GT-context LMDB}
TEACHER=${TF_TEACHER_CKPT:?TF_TEACHER_CKPT must be set}
CAPS=${TF_CAPTION_ROOT:?TF_CAPTION_ROOT must be set}

case "$ARM" in
  tf10k)   EXTRA="keep_last_ckpts=99";;                      # TF + pointwise MSE
  tfkl10k) EXTRA="ode_loss_type=kl_local keep_last_ckpts=99";;  # TF + local KL
  *) echo "bad ARM=$ARM (want tf10k or tfkl10k)" >&2; exit 2;;
esac

# THE GUARD: ODE_TF_CONTEXT selects GT context in the dataset and makes it
# verify every file's `context: "gt"` tag. ODE_ROLLOUT must stay unset --
# ChunkedODEDataset raises if both are on, because the cache path is exactly
# what this arm removes.
# The TF LMDB is the v14 LEGACY layout (trajectory [n_snap, F, ...] +
# z_noisy/z_clean), which af_utils/dataset.py reads directly: it already
# fetches clean_x_gt from zarr, i.e. GT teacher-forced context. So
# chunked_lmdb=false, and the chained-reader flags are NOT used.
unset ODE_TF_CONTEXT ODE_ROLLOUT
unset ODE_ALLDIR ODE_ALLDIR_PAD8 ODE_RANDOM_CF
export AF_SNAPSHOT_STEPS="0,15,18,19,-1" AF_EVAL_STEPS=20
export AF_NUM_FRAMES=${TF_FRAMES:-27}   # must match the recorder's GL_FRAMES

# MATCHED TO roll10k1a_strict1 / rollkl10k1a_strict1 -- the arms the paper
# actually ships -- NOT to the roll10k/rollkl10k entries in the arm table.
# Those straggler runs used the one-action, no-curriculum, SINGLE-BRANCH
# recipe: alldir_batches=false ode_curriculum=false
# ode_rollout_single_branch=true, with ODE_ONE_ACTION=1 picking one of the nine
# stored compass chains per sample.
#
# The one-action selector is not needed here and is deliberately absent: a
# teacher-forced recording has exactly ONE chain per window by construction,
# because the actions are the real ones. lambda_cf=0.0 is the packed-path
# equivalent of single-branch -- with a single variant the cf slot holds the
# same file, so the second branch must carry no loss.
#
# REMAINING, INTRINSIC DIFFERENCE: the baseline trains on one of nine synthetic
# compass commands per sample; this arm trains on the real action stream. That
# cannot be matched without making the teacher forcing incoherent, and belongs
# in the paper rather than being presented as fully matched.
EXTRA="alldir_batches=false ode_curriculum=false $EXTRA"

# TF_RUN_TAG distinguishes a replicate run (e.g. the 8-node fallback fleet)
# from the primary one. The SEED is pinned identically on purpose: the two
# runs must differ only in how the 32 ranks were allocated, so a divergence
# points at the launch topology and nothing else.
TAG=${TF_RUN_TAG:-}
LOGDIR=$OUT/run_${ARM}${TAG}
mkdir -p "$LOGDIR"
if [ -f "$LOGDIR/.train_done" ]; then
  echo "[tf-arm] ${ARM}${TAG} already complete ($LOGDIR/.train_done)"; exit 0
fi

cd "$CODE"
set -x
${LAUNCHER:-python} action-forcing/train.py \
  --config configs/action_ode_distill_F.yaml \
  chunked_lmdb=false ode_chunked_supervision=false \
  num_training_frames=${TF_FRAMES:-27} \
  cd_teacher_loss_enabled=false cd_student_loss_enabled=false \
  $EXTRA \
  clean_root="$LMDB" cf_root="$LMDB" \
  clean_only=true require_cf=false lambda_cf=0.0 \
  random_steps="[0,15,18,19]" eval_inference_steps=20 \
  caption_root="$CAPS" \
  eval_interval=999999 madrid_chain_eval_enabled=false \
  generator_ckpt="$TEACHER" \
  total_steps=$TS save_interval=${SAVE_EVERY:-$TS} \
  ckpt_skip_optimizer=true ckpt_local_stage=true \
  seed=${TF_SEED:-0} \
  logdir="$LOGDIR" config_name=tf_${ARM}${TAG} wandb_name=tf_${ARM}${TAG} \
  && touch "$LOGDIR/.train_done"

# LAUNCH-FLAKE RETRY, ported from train_flip2_arms_cde.sh: three arm launches
# in the shipped campaign died on transient startup networking BEFORE step 1.
# Retry once iff the log shows that signature and training never started.
set +x
if [ ! -f "$LOGDIR/.train_done" ] && [ -f "$LOGDIR/train.log" ] \
   && grep -qaE "RendezvousConnectionError|DistNetworkError|RemoteDisconnected|Failed to recv|sentry" "$LOGDIR/train.log" \
   && ! grep -qa "Trainer ready" "$LOGDIR/train.log"; then
  echo "[tf-arm] LAUNCH-FLAKE on $ARM: startup network failure, retrying once in 90s"
  sleep 90
  exec "$0" "$ARM"
fi
