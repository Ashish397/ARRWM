#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-truth
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 (user): step-1000 run 1 and run 1d, rides' TRUE actions, 30 s rollouts on 8 eval rides that move.
# Memory settings: base = 3 real seed chunks, 7-chunk window (as trained) | kv14 = 3 seed, 14-chunk window |
# s7 = 7 seed chunks, 7-chunk window | s7pin = 7 seed chunks pinned + 7-chunk recent window (span 14, sink 21) |
# s3pin = 3 seed chunks pinned + 7-chunk recent window (span 10, sink 9). Videos: REAL | 5 settings per ride and ckpt.
set -uo pipefail
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tst_env.sh
say() { echo "[TN-TRUTH $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
cd $A/code
RIDES=(fb-green-20240320214048 fb-green-20240320070849 fb-plaza-20240502103852 fb-plaza-20240315005637 fb-campus-20240320064102 fb-residential-20240328053605 fb-street-20240323065916 fb-street-20240407024024)
CK_R1=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n/dmd10k_phase3_pureroll_asdesigned_dec11_4n_j9293584/phase1_step0001000.pt.lean.pt
CK_R1D=$(r1d_ckpt 1000).lean.pt
for c in $CK_R1 $CK_R1D; do [ -s $c ] || { say "missing $c"; exit 1; }; done
declare -A SET=([base]="--seed-chunks 3 --kv-chunks 7" [kv14]="--seed-chunks 3 --kv-chunks 14" [s7]="--seed-chunks 7 --kv-chunks 7"
                [s7pin]="--seed-chunks 7 --kv-chunks 14 --sink 21" [s3pin]="--seed-chunks 3 --kv-chunks 10 --sink 9")
ORDER="base kv14 s7 s7pin s3pin"
gen() {  # gpu ck_name ck setting
  local g=$1 n=$2 ck=$3 s=$4
  CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $NUMA $PY gen_long_true.py --ckpt $ck --tag tr_${n}_$s --contexts "${RIDES[@]}" \
    --action TRUE --gen-chunks 40 --seed 0 --carn-commit off --out $A/out/long ${SET[$s]} 2>&1 \
    | grep --line-buffered -E "^\[long\]|Error|Traceback|sink_size|prefilled" | sed -u "s/^/[$n $s] /"
}
JOBS=(); for n in r1 r1d; do for s in $ORDER; do JOBS+=("$n $s"); done; done
for g in 0 1 2 3; do
  ( i=$g; while [ $i -lt ${#JOBS[@]} ]; do set -- ${JOBS[$i]}; ck=$CK_R1; [ $1 = r1d ] && ck=$CK_R1D; gen $g $1 $ck $2; i=$((i + 4)); done ) &
done; wait
for n in r1 r1d; do for s in $ORDER; do say "$n $s files=$(ls $A/out/long/tr_${n}_$s/*_TRUE_s0_long.pt 2>/dev/null | wc -l)"; done; done
say "ROLLOUTS DONE"
V=$A/out/vid_truth_s1000; mkdir -p $V
VJ=(); for n in r1 r1d; do for c in "${RIDES[@]}"; do VJ+=("$n $c"); done; done
for g in 0 1 2 3; do
  ( i=$g; while [ $i -lt ${#VJ[@]} ]; do set -- ${VJ[$i]}; n=$1 c=$2; nm="Run 1"; [ $n = r1d ] && nm="Run 1d"
      CUDA_VISIBLE_DEVICES=$g $PY truth_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --cols 3 --out $V/truth_${n}_s1000_$c.mp4 \
        --cmdline "gen_long_true.py --ckpt ${n}_s1000 --action TRUE --gen-chunks 40 --carn-commit off  {base: --seed-chunks 3 --kv-chunks 7 | kv14: --kv-chunks 14 | s7: --seed-chunks 7 | s7pin: --seed-chunks 7 --kv-chunks 14 --sink 21 | s3pin: --kv-chunks 10 --sink 9}" \
        --pt $(for s in $ORDER; do echo $A/out/long/tr_${n}_$s/${c}_TRUE_s0_long.pt; done) \
        --labels "$nm s1000: 3 seed chunks, 7-chunk window (as trained)" "$nm: 3 seed, 14-chunk window" "$nm: 7 seed chunks, 7-chunk window" \
                 "$nm: 7 seed chunks pinned + 7 recent" "$nm: 3 seed chunks pinned + 7 recent" \
        2>&1 | grep -E '^\[vid\] done|Error|Traceback'
      i=$((i + 4)); done ) &
done; wait
say "ALL DONE $V ($(ls $V/*.mp4 | wc -l) videos)"
