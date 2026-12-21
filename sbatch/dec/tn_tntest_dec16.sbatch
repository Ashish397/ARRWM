#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-tntest
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-16 (user: "Run your tests, both of them" + "is most of the TN gradient MEAN+M1 or TV+M2?"; 1 node-hour allowed).
#  test 1: no TN s1000, inference-only per-chunk MEAN anchor to the seed mean / to TN's gt_window mean, 16 moving rides,
#          60 s, true actions, no pinning; videos REAL | 1d | no TN | no TN + seed mean | no TN + real-ride mean.
#  test 2: single chunk from 6 REAL context chunks, true action, 24 rides x 6 positions, init / 1d / no TN.
#  TN gradient split: per-term TN loss gradient norm (MEAN, M1, M2, TV) on 1d and no TN rollouts, 12 rides x 3 depths.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
export ARRWM_BUNDLES=$A/bundles/eval64_dec15_index.json
say() { echo "[TN-TNTEST $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
L=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n
NOTN=${L}_R1d_NOTN_dec15/dmd10k_phase3_pureroll_asdesigned_dec11_4n_R1d_NOTN_dec15_j9436237/phase1_step0001000.pt.lean.pt
R1D=$(r1d_ckpt 1000).lean.pt; INIT=$A/ckpt/ode400_init.lean.pt
for f in $NOTN $R1D $INIT; do [ -s $f ] || { say "missing $f"; exit 1; }; done
V16=(fb-campus-20240315080830 fb-campus-20240323030313-w2 fb-green-20240312054705 fb-green-20240312144620 fb-green-20240320070849
     fb-green-20240320214048 fb-green-20240417121604 fb-plaza-20240319123020-w2 fb-plaza-20240405024837 fb-residential-20240325030824
     fb-residential-20240327053741 fb-residential-20240404152201 fb-residential-20240405100242 fb-street-20240323065916
     fb-street-20240326234828 fb-urban_other-20240426080313)
P24=(fb-campus-20240307092450 fb-campus-20240320064102 fb-campus-20240323030313-w2 fb-campus-20240327034026-w2 fb-green-20240312144620
     fb-green-20240318073934 fb-green-20240320070849 fb-green-20240320214048-w2 fb-green-20240322130722 fb-green-20240406140212-w2
     fb-green-20240407104529 fb-green-20240416112554 fb-green-20240430073022 fb-plaza-20240315005637 fb-plaza-20240319081151
     fb-plaza-20240319123020-w2 fb-plaza-20240322124215-w2 fb-plaza-20240502103852 fb-residential-20240325030824
     fb-residential-20240328053605 fb-residential-20240404152201 fb-residential-20240405062944 fb-residential-20240405100242-w2
     fb-residential-20240408001250-w2)
O=$A/out/tnx_dec16; mkdir -p $O
run() { local g=$1 tag=$2; shift 2; CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY "$@" 2>&1 | grep --line-buffered -E "^\[(long|probe|grad)|Error|Traceback|error" | sed -u "s/^/[$tag] /"; }
# test 1 rollouts (GPU 0, 1)
( run 0 seed gen_long_true.py --ckpt $NOTN --tag tnx_notn_meanseed_s1000 --contexts "${V16[@]}" --action TRUE --gen-chunks 80 --seed 0 \
    --carn-commit off --out $A/out/long --seed-chunks 3 --kv-chunks 7 --sink 0 --mean-anchor seed ) & P0=$!
( run 1 gt gen_long_true.py --ckpt $NOTN --tag tnx_notn_meangt_s1000 --contexts "${V16[@]}" --action TRUE --gen-chunks 80 --seed 0 \
    --carn-commit off --out $A/out/long --seed-chunks 3 --kv-chunks 7 --sink 0 --mean-anchor gt ) & P1=$!
# test 2 + gradient split (GPU 2, 3)
( run 2 p-init tn_probe_dec16.py probe $INIT init $O "${P24[@]}"; run 2 p-1d tn_probe_dec16.py probe $R1D r1d $O "${P24[@]}" ) &
( run 3 p-notn tn_probe_dec16.py probe $NOTN notn $O "${P24[@]}"; run 3 g-1d tn_probe_dec16.py grad $R1D r1d $O "${P24[@]:0:12}";
  run 3 g-notn tn_probe_dec16.py grad $NOTN notn $O "${P24[@]:0:12}" ) &
wait $P0 $P1
say "test-1 rollouts seed=$(ls $A/out/long/tnx_notn_meanseed_s1000/*_long.pt 2>/dev/null | wc -l) gt=$(ls $A/out/long/tnx_notn_meangt_s1000/*_long.pt 2>/dev/null | wc -l)"
VD=$A/out/vid_tnx_meananchor; mkdir -p $VD
render() { local g=$1; shift; for c in "$@"; do
  CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 28 --cols 3 --out $VD/tnx_$c.mp4 \
    --cmdline "gen_long_true.py --action TRUE --gen-chunks 80 --carn-commit off --seed-chunks 3 --kv-chunks 7 --sink 0 | step 1000 | panels 4-5: --mean-anchor seed / gt (inference only)" \
    --pt $A/out/long/e64_r1d_s1000/${c}_TRUE_s0_long.pt $A/out/long/e64_notn_s1000/${c}_TRUE_s0_long.pt \
         $A/out/long/tnx_notn_meanseed_s1000/${c}_TRUE_s0_long.pt $A/out/long/tnx_notn_meangt_s1000/${c}_TRUE_s0_long.pt \
    --labels "Run 1d (full recipe)" "No TN" "No TN + seed mean (inference)" "No TN + real-ride mean (inference)" 2>&1 | grep -E '^\[vid\] done|Error|Traceback'
done; }
( render 0 "${V16[@]:0:8}" ) & ( render 1 "${V16[@]:8:8}" ) &
wait
say "VIDEOS $(ls $VD/*.mp4 2>/dev/null | wc -l) probe=$(ls $O/probe_*.json 2>/dev/null | wc -l) grad=$(ls $O/grad_*.json 2>/dev/null | wc -l)"
say "ALL DONE"
