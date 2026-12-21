#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-r1probe
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# 2026-12-12 loss-motion probe on run 1 step 1000 (j9293584): run 1's exact args + resume + every lr 0.
# 30 probe steps = 5 commands (back, forward, left, right, recorded) x depths 4/20 x DMD scoring t 900/600/300.
# Per step: forward motion + yaw of student / teacher / fake score / real footage, and of the chunk moved down each
# loss's gradient (pure DMD, TN anchor, DMD+TN, critic, GAN); grad norms + cosines; critic error on real vs student.
export AD_TAG=R1PROBE
export AD_EXTRA_MORE="auto_resume=true update_guard=false probe_loss_motion=true probe_flip_enabled=true probe_cmd_mode=4dirrec probe_depths=4x20 probe_dmd_ts=900x600x300 dfake_gen_update_ratio=1 interaction_grad_telemetry_every=1 gan_grad_telemetry_every=0 lr=0.0 gan_lr=0.0 fake_lr=0.0 forward_noiser_lr=0.0 reverse_noiser_lr=0.0 max_steps=1030 checkpoint_interval=999999 sample_interval=999999"
exec bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
