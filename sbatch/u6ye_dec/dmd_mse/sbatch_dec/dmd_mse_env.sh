#!/bin/bash
# Shared names and paths for the Dec-03 run "final-model DMD recipe (no_gan),
# started from the MSE ODE checkpoint". Sourced by the dmd_mse_*_dec03 scripts.
# Everything here is u6ye-only. Run names contain "mseinit" and "dec03" so no
# existing run directory can be resumed or overwritten.

export DMD_CODE=/scratch/u6ye/as1748.u6ye/ARRWM
export DMD_CAMP=/projects/u6ye/as1748.u6ye/iclr_dec/dmd_mse
export DMD_STATE=$DMD_CAMP/state
export DMD_PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10

# Starting checkpoints (md5 checked 2026-12-03, Isambard == local copy):
#   MSE dfec034cf5e7f3ae83d6c9cf64ef840e   KL 3c7195861c230d43c6966569b4076f15
export DMD_ODE_MSE=$DMD_CODE/logs/ode14e_pilot/run3_flip2_roll10k/action_ode_step0000400.pt
export DMD_ODE_KL=$DMD_CODE/logs/ode14e_pilot/run3_flip2_rollkl10k/action_ode_step0000400.pt

# Run names (log_dir = logs/dmd10k_<DARM>, run dir = .../dmd10k_<DARM>_j<jobid>)
export DMD_GATE_DARM=phase3_stationary_definitive_8n_no_gan_klgate_dec03
export DMD_STAT_DARM=phase3_stationary_definitive_8n_no_gan_mseinit_gbs32_dec03
export DMD_ROLL_DARM=phase3_rolling_definitive_4n_no_gan_mseinit_gbs16_dec03

# Inputs the launchers reference (checked by dmd_check_inputs).
DMD_INPUTS=(
  "$DMD_ODE_MSE" "$DMD_ODE_KL"
  "$DMD_CODE/logs/v14e_pca8_raw/causal_lora_step0005000.pt"
  "$DMD_CODE/analysis/.dmd_weunz_manifest_min69.pt"
  "$DMD_CODE/action_query/checkpoints/ss_vae_8free.pt"
  "$DMD_CODE/configs/action_forcing_phase3_dmd.yaml"
  "$DMD_CODE/configs/holdout_rides.txt"
  "/scratch/u6ye/as1748.u6ye/ARRWM_data/gan_aligned_discrimination/surrogate_field_2708/local_vjp_granular_audit_r0_h6158256/exact_residual_ladder_2808/decoder_shaped_all_residual_seed0.pt"
  "/scratch/u6ye/as1748.u6ye/frodobots/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors"
  "/scratch/u6ye/as1748.u6ye/frodobots/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
  "/scratch/u6ye/as1748.u6ye/frodobots/hf_cache"
  "/scratch/u6ye/as1748.u6ye/torch_home/hub/checkpoints/vgg16-397923af.pth"
  "/scratch/u6ye/as1748.u6ye/torch_home/hub/checkpoints/scaled_offline.pth"
  "/scratch/u6ye/as1748.u6ye/torch_home/hub/facebookresearch_co-tracker_main"
  "/projects/u6ye/fbots/frodobots_encoded_weunz"
  "/projects/u6ye/fbots/frodobots_encoded_weu_holdout"
  "/projects/u6ye/fbots/frodobots_motion"
  "/projects/u6ye/fbots/frodobots_captions/train"
  "$DMD_PY"
)

dmd_check_inputs() {
  local bad=0 p
  for p in "${DMD_INPUTS[@]}"; do
    if [ -e "$p" ]; then printf 'ok      %s\n' "$p"; else printf 'MISSING %s\n' "$p"; bad=1; fi
  done
  # The Wan base weights are found through configs/default_config.yaml, read
  # at import time by utils/wan_wrapper.py (it cannot be a command-line override).
  local wan
  wan=$(sed -n 's/^wan_model_path:[[:space:]]*//p' "$DMD_CODE/configs/default_config.yaml")
  if [ "$wan" = /scratch/u6ye/as1748.u6ye/frodobots ]; then
    printf 'ok      wan_model_path=%s\n' "$wan"
  else
    printf 'WRONG   wan_model_path=%s (need /scratch/u6ye/as1748.u6ye/frodobots)\n' "$wan"; bad=1
  fi
  return $bad
}

# The launchers read many optional environment knobs. sbatch exports the
# submitting shell's environment, so clear every one of them before setting
# the few this run uses: nothing from the login shell can change the recipe.
dmd_clean_env() {
  local v
  for v in $(compgen -v | grep -E '^PHASE3_' || true); do unset "$v"; done
  unset DARM ODE_CKPT MAXSTEPS DEXTRA CKPT_EVERY STAT_ANCHOR D42_AFTER D42_NS \
        COMMITDEDRIFT ARRWM_SRUN_ARGS ARRWM_MASTER_ADDR ARRWM_MASTER_PORT \
        NCCL_NVLS_ENABLE COMMON WANDB_MODE WANDB_API_KEY \
        ARRWM_ZARR_REMAP ARRWM_ZARR_SEARCH_PATH ARRWM_MANIFEST_PICKLE TORCH_HOME
}

# md5 over the five training sources, same recipe as the launcher's
# [ARRWM-PROVENANCE] line. 03d9db5fc947bcffe734f4a214954c4d on 2026-12-03.
dmd_srcmd5() {
  ( cd "$DMD_CODE" && cat model/dmd_action_forcing.py model/anti_collapse.py model/ladd_disc.py \
      pipeline/action_forcing_training.py trainer/causal_action_forcing_train.py | md5sum | cut -d' ' -f1 )
}

# Kill any stray trainer and wait until every GPU in the allocation is empty.
# (September launch-race OOM: memory stranded on 1-3 GPUs by a previous attempt.)
dmd_drain_gpus() {
  local try max_used out
  for try in 1 2 3 4 5 6 7 8 9 10; do
    out=$(timeout 180 srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 bash -c \
      'pkill -9 -f "[c]ausal_action_forcing_train.py" 2>/dev/null; sleep 3; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null | sed "s/^/$(hostname) /"' 2>&1 || true)
    max_used=$(printf '%s\n' "$out" | awk -F', ' 'NF==2 && $2+0>m {m=$2+0} END{print m+0}')
    echo "[gpu-drain try=$try] gpus_reported=$(printf '%s\n' "$out" | grep -c ', ') max_memory_used_MiB=$max_used"
    if [ "$(printf '%s\n' "$out" | grep -c ', ')" -ge $((SLURM_NNODES * 4)) ] && [ "$max_used" -lt 500 ]; then
      echo "[gpu-drain] all GPUs empty"; return 0
    fi
    sleep 20
  done
  echo "[gpu-drain] WARNING: GPUs not confirmed empty after 10 tries; last report:"; printf '%s\n' "$out" | tail -40
  return 1
}

# True when the launcher has just asked Slurm to requeue this job.
dmd_requeue_requested() {  # $1 = phase log
  tail -n 6 "$1" 2>/dev/null | grep -q 'scontrol requeue for fresh nodes'
}

# Find the offline wandb folder a phase wrote, from its log.
dmd_wandb_dir_from_log() {  # $1 = phase log
  local rel
  rel=$(grep -a -o 'Run data is saved locally in [^ ]*' "$1" 2>/dev/null | tail -n 1 | awk '{print $NF}')
  [ -n "$rel" ] && printf '%s/%s\n' "$DMD_CODE" "$rel"
}
