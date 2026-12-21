#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-notncam
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-15 (user: "show me that campus video no TN no frame pinning"): ONE video, campus 080830, s1000, no pinning,
# REAL | 1d | no CARN | no G | no TN (one new rollout: no TN).
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
cd $A/code; c=fb-campus-20240315080830
CK=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOTN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOTN_dec15_j9436237/phase1_step0001000.pt
[ -s $CK.lean.pt ] || $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; save_lean_checkpoint(sys.argv[1])" $CK 2>&1 | tail -1
$PY gen_long_true.py --ckpt $CK.lean.pt --tag tr_notn_s1000_nopin_60s --contexts $c --action TRUE --gen-chunks 80 --seed 0 \
  --carn-commit off --out $A/out/long --seed-chunks 3 --kv-chunks 7 --sink 0 2>&1 | grep -E "\[long\]|Traceback|Error"
$PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 3 --out $A/out/nopin5_s1000_$c.mp4 \
  --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 (NO pinning) | step 1000" \
  --pt $A/out/long/tr_r1d_s1000_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_nocarn_s1000_nopin_60s/${c}_TRUE_s0_long.pt \
       $A/out/long/tr_nog_s1000_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_notn_s1000_nopin_60s/${c}_TRUE_s0_long.pt \
  --labels "Run 1d s1000" "No CARN s1000" "No G s1000" "No TN s1000" 2>&1 | grep -E "vid\] done|Traceback|Error"
ls -l $A/out/nopin5_s1000_$c.mp4
