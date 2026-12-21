#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-gall
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-15 (user: "run 1d but apply G to every chunk that the model pops out"): ONE video, campus 080830, run 1d s1000,
# no pinning, G applied in the loop to every generated chunk at full strength (alpha 1, no cap, no moment preservation).
# REAL | run 1d (no pin, existing rollout) | run 1d + G on every chunk.
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/abl60_dec15_index.json
cd $A/code; c=fb-campus-20240315080830
$PY gen_long_true.py --ckpt $(r1d_ckpt 1000).lean.pt --tag tr_r1d_s1000_nopin_Gall_60s --contexts $c --action TRUE --gen-chunks 80 \
  --seed 0 --out $A/out/long --seed-chunks 3 --kv-chunks 7 --sink 0 --carn-commit on --carn-alpha 1.0 --carn-cap 0 --carn-no-preserve 2>&1 \
  | grep -E "reverse_noiser|CARN|\[long\]|Traceback|Error"
$PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 3 --out $A/out/gall_s1000_$c.mp4 \
  --cmdline "gen_long_true.py --gen-chunks 80 --seed-chunks 3 --kv-chunks 7 --sink 0 (no pinning) | right: --carn-commit on --carn-alpha 1.0 --carn-cap 0 --carn-no-preserve (G on every chunk) | step 1000" \
  --pt $A/out/long/tr_r1d_s1000_nopin_60s/${c}_TRUE_s0_long.pt $A/out/long/tr_r1d_s1000_nopin_Gall_60s/${c}_TRUE_s0_long.pt \
  --labels "Run 1d s1000, no pinning" "Run 1d s1000 + G on every chunk" 2>&1 | grep -E "vid\] done|Traceback|Error"
ls -l $A/out/gall_s1000_$c.mp4
