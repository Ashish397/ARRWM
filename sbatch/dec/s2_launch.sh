#!/bin/bash
# Dec-14 conddisc TESTER Stage 2 launcher -- run ON THE LOGIN NODE, ONLY after Stage 0 + Stage 1 pass AND the user's go.
# Two 1-node arms resumed from the SAME run-1d checkpoint (step S0), N outer steps each, identical settings except the switch:
#   arm B: pixel_gan_cond_enabled=true + pixel_gan_cond_warm_from_uncond=true (needs s2_warm_from_uncond.patch applied)
#   arm A: unconditional (= run 1d continued on 1 node; the needed control: 1 node = global batch 4, not 16)
# B runs first (it exercises the new code path); A starts only if B ends OK (afterok), so a broken B costs no A hours.
# Same mechanics as scratchpad resume_r1d.sh: held job, new run dir, hard link of the run-1d checkpoint, auto_resume, release.
#   S0=400 N=200 bash s2_launch.sh
set -euo pipefail
S0=${S0:?resume step (400 or 600, chosen in Stage 0)}; N=${N:-200}
ssh -n -o BatchMode=yes as1748.u6ye@u6ye.aip2.isambard "set -e
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
grep -q pixel_gan_cond_warm_from_uncond /scratch/u6ye/as1748.u6ye/ARRWM/trainer/causal_action_forcing_train.py || { echo 'warm patch NOT applied'; exit 1; }
SRC=\$(r1d_ckpt $S0); ls -la \$SRC
cd /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec
export AD_MANIFEST_PICKLE=/scratch/u6ye/as1748.u6ye/ARRWM/logs/dmd10k_phase3_pureroll_asdesigned_dec11_1n_R2SMK/.ride_manifest.pt
export AD_ZARR_SEARCH_PATH=/projects/u6ye/fbots/frodobots_encoded:/projects/u6ye/fbots/frodobots_encoded_weu_holdout
COMMON='encoded_root=/projects/u6ye/fbots/frodobots_encoded holdout_zarr_list=configs/holdout_rides_run2.txt scene_sampler_enabled=true scene_labels_path=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/scene_labels_frodobots_encoded.json stat_anchor_loss_weight=0.1 stat_anchor_M2_short_weight=1.108 stat_anchor_TV_short_weight=3.548 stat_anchor_M1_short_weight=5.270e-7 stat_anchor_MEAN_short_weight=23.42 pixel_gan_weight=0.3 generator_action_z_guidance_weight=0.3 carn_align_reject=1.0 carn_align_local=true pixel_gan_d_steps=5 pixel_gan_g_ramp=20 sample_interval=15 scene_shares=green:0.15,urban_other:0.02 scene_exclude_extra=indoor scene_max_uses=3 pixel_gan_g_delay=0 auto_resume=true update_guard_abort=false update_guard_max_resyncs=1000000 max_steps=$((S0 + N)) checkpoint_interval=100 keep_last_n_checkpoints=3'
launch() {   # launch ARM EXTRA DEP
  export AD_TAG=R1eAB\$1_s$S0
  export AD_EXTRA_MORE=\"\$COMMON \$2\"
  local dep=\"\"; [ -n \"\$3\" ] && dep=\"--dependency=afterok:\$3\"
  local J=\$(sbatch --parsable --hold --nodes=1 --time=02:45:00 --job-name=tn-r1e\$1 \$dep --export=ALL tn_ad_proll_dec11.sbatch)
  local B=\$LG/dmd10k_phase3_pureroll_asdesigned_dec11_1n_\$AD_TAG
  mkdir -p \$B/dmd10k_phase3_pureroll_asdesigned_dec11_1n_\${AD_TAG}_j\$J >&2
  ln \$SRC \$B/dmd10k_phase3_pureroll_asdesigned_dec11_1n_\${AD_TAG}_j\$J/ >&2
  ls -la \$B/dmd10k_phase3_pureroll_asdesigned_dec11_1n_\${AD_TAG}_j\$J >&2
  scontrol release \$J >&2
  echo \$J
}
JB=\$(launch B 'pixel_gan_cond_enabled=true pixel_gan_cond_mis_weight=1.0 pixel_gan_cond_warm_from_uncond=true' '')
JA=\$(launch A '' \$JB)
echo ARM_B=\$JB ARM_A=\$JA; squeue -j \$JB,\$JA -h -o '%i %j %T %R %D %l'"
