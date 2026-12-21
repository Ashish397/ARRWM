#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-eval1v1d
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-14 (user: "1000 step videos of just run 1 and run 1d"): run 1 step-1000 rollouts (same protocol: 28 held-out
# contexts, RANDSEG seed 0, 60 s, CARN off), video contexts FIRST, then 2-panel videos Run 1 s1000 | Run 1d s1000
# (commands burned in), then the remaining contexts + judge + action following for like-for-like numbers.
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/evalset_dec12_index.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
export TORCH_HOME=/scratch/u6ye/as1748.u6ye/torch_home
say() { echo "[TN-EVAL1V1D $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
CK=$LG/dmd10k_phase3_pureroll_asdesigned_dec11_4n/dmd10k_phase3_pureroll_asdesigned_dec11_4n_j9293584/phase1_step0001000.pt.lean.pt
[ -s "$CK" ] || { say "no lean $CK"; exit 1; }
T1=es_r1_s1000; TD=es_r1d_s1000
cd $A/code
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
VC=(fb-green-20240319135623 fb-plaza-20240304015256 fb-campus-20240315080830 fb-residential-20240328053605 fb-street-20240322202353 fb-urban_other-20240502010603 fb-indoor-20240312072506 ego4d-bristol-05 sekai-walk-03)
gen() {  # gen ctx... : split across 4 GPUs, skip done
  local todo=(); for c in "$@"; do [ -s $A/out/long/$T1/${c}_RANDSEG_s0_long.pt ] || todo+=("$c"); done
  [ ${#todo[@]} -eq 0 ] && return
  local pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!todo[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${todo[$i]}"); done
    [ ${#sub[@]} -eq 0 ] && continue
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "$CK" --tag $T1 --contexts "${sub[@]}" --action RANDSEG \
        --seg-len 8 --seed 0 --last-chunk 82 --carn-commit off --out $A/out/long 2>&1 \
        | grep --line-buffered -E "^\[long\]|Error|Traceback" | sed -u "s/^/[$T1 g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
}
gen "${VC[@]}"
say "video contexts done"
O=$A/out/vid_r1vs1d_s1000; mkdir -p $O
g=0; for c in "${VC[@]}"; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --randseg-seed 0 --out $O/r1vs1d_s1000_$c.mp4 \
      --pt $A/out/long/$T1/${c}_RANDSEG_s0_long.pt $A/out/long/$TD/${c}_RANDSEG_s0_long.pt \
      --labels "Run 1 step 1000" "Run 1d step 1000" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait
say "VIDEOS DONE"
gen "${CTX[@]}"
say "$T1 files=$(ls $A/out/long/$T1/*_long.pt 2>/dev/null | wc -l)"
$PY analyse_long.py $A/out/long/$T1 2>&1 | grep -v Warn > $A/out/stats_${T1}.txt
$PY paired_long.py $A/out/long/$TD $A/out/long/$T1 > $A/out/paired_${TD}_vs_${T1}.txt 2>&1
CUDA_VISIBLE_DEVICES=0 $PY judge_frames.py score $A/out/judge_r4 $T1 2>&1 | grep -E "judge|Error|Traceback"
$PY judge_summary.py $A/out/judge_r4 es_init $T1 $TD real 2>&1 | grep -v -i warn
mkdir -p $A/out/af_es; cd $A/rec
if [ ! -s $A/out/af_es/af_${T1}_g0.csv ]; then
  for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af_es/af_${T1}_g$g.csv $g 4 $T1 2>&1 | grep -v Warn & done; wait
fi
say "ALL DONE"
