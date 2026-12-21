#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-r1pairs
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-12 CARN pair inspection (user: the two rollouts side by side, the alignment number that decides what gets cut,
# old vs new alignment). Resumes run 1 step 1000 (j9293584) with run 1's exact args + every lr 0 (nothing learns),
# 12 generator steps; the trainer dumps the exact (rollout 1, rollout 2) pairs F trains on (carn_pair_dump_dir).
# Then carn_pair_view.py: old global alignment (deployed) vs option A (global + per-tile), CSV + per-pair PNG/mp4.
# The run uses the deployed launcher (flash off since Dec-12; reviewed equivalent for every training input).
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis
DUMP=$A/out/carn_pairs_r1s1000/dump; OUT=$A/out/carn_pairs_r1s1000/view
mkdir -p $DUMP $OUT
export AD_TAG=R1PAIRS
export AD_EXTRA_MORE="auto_resume=true update_guard=false dfake_gen_update_ratio=1 lr=0.0 gan_lr=0.0 fake_lr=0.0 forward_noiser_lr=0.0 reverse_noiser_lr=0.0 max_steps=1012 checkpoint_interval=999999 sample_interval=999999 carn_pair_dump_dir=$DUMP"
bash /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_ad_proll_dec11.sbatch
echo "[TN-R1PAIRS $(date -u +%FT%TZ)] trainer done rc=$? dumps=$(ls $DUMP | wc -l)"
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots FFMPEG=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/ffmpeg
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache
cd $A/code && CUDA_VISIBLE_DEVICES=0 $PY carn_pair_view.py $DUMP $OUT 2>&1 | grep -v Warn | tail -400
echo "[TN-R1PAIRS $(date -u +%FT%TZ)] ALL DONE"
