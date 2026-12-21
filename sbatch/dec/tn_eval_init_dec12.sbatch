#!/bin/bash
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=tn-evinit
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=01:15:00
#SBATCH --no-requeue
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/slurm/%x_%j.out
# Dec-12 (user: "did training occur?"): run 1's STARTING checkpoint (KL ODE init, ode14e_pilot/run3_flip2_rollkl10k
# action_ode_step0000400.pt -- the ode_generator_checkpoint every Dec run starts from) vs run 1 step 1000.
# Same protocol as tn_eval_r1_dec12 (j9297775): RANDSEG commands (8 commands x 8 chunks = 6 s each, seed 0, identical for
# every model), 32 panel rides, 60 s, CARN off. Run 1 s1000 rollouts already exist (rs8_r1_s1000) and are reused.
# Outputs: rollouts out/long/rs8_ode400, stats, paired vs run 1 s1000, action following, 2-panel videos on the 6
# face-checked contexts (commands burned in locally afterwards).
set -uo pipefail
A=/projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis; LG=/scratch/u6ye/as1748.u6ye/ARRWM/logs
PY=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm/bin/python3.10; E=/scratch/u6ye/as1748.u6ye/miniforge3/envs/arrwm
export ARRWM_ROOT=/scratch/u6ye/as1748.u6ye/ARRWM ARRWM_BUNDLES=$A/bundles/panel32_seed_bundles_isb.json ARRWM_WAN=/scratch/u6ye/as1748.u6ye/frodobots
export PYTHONPATH=/scratch/u6ye/as1748.u6ye/ARRWM PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/scratch/u6ye/as1748.u6ye/frodobots/hf_cache TMPDIR=/tmp
say() { echo "[TN-EVINIT $(date -u +%FT%TZ) j$SLURM_JOB_ID] $*"; }
ODE=$LG/ode14e_pilot/run3_flip2_rollkl10k/action_ode_step0000400.pt
OL=$A/ckpt/ode400_init.lean.pt
TR=rs8_r1_s1000; TI=rs8_ode400
cd $A/code
[ "$(ls $A/out/long/$TR/*_long.pt 2>/dev/null | wc -l)" -ge 32 ] || { say "missing run 1 s1000 rollouts"; exit 1; }
if [ ! -s "$OL" ]; then
  $PY -c "import sys; sys.path.insert(0,'/scratch/u6ye/as1748.u6ye/ARRWM'); from interactive.engine import save_lean_checkpoint; print(save_lean_checkpoint(sys.argv[1], sys.argv[2]))" "$ODE" "$OL" 2>&1 | tail -2
fi
[ -s "$OL" ] || { say "no lean ckpt $OL"; exit 1; }
CTX=($($PY -c "import json;print(' '.join(r['context_id'] for r in json.load(open('$ARRWM_BUNDLES'))['rows']))"))
if [ "$(ls $A/out/long/$TI/*_long.pt 2>/dev/null | wc -l)" -lt 32 ]; then
  pids=()
  for g in 0 1 2 3; do
    sub=(); for i in "${!CTX[@]}"; do [ $((i % 4)) -eq $g ] && sub+=("${CTX[$i]}"); done
    ( CUDA_VISIBLE_DEVICES=$g ARRWM_DEVICE=cuda:0 $PY gen_long.py --ckpt "$OL" --tag $TI --contexts "${sub[@]}" --action RANDSEG \
        --seg-len 8 --seed 0 --last-chunk 82 --carn-commit off --out $A/out/long 2>&1 \
        | grep --line-buffered -E "^\[long\]|Error|Traceback" | sed -u "s/^/[$TI g$g] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
fi
say "$TI files=$(ls $A/out/long/$TI/*_long.pt 2>/dev/null | wc -l)"
$PY analyse_long.py $A/out/long/$TI 2>&1 | grep -v Warn > $A/out/stats_${TI}.txt
$PY paired_long.py $A/out/long/$TR $A/out/long/$TI > $A/out/paired_${TR}_vs_${TI}.txt 2>&1
O=$A/out/vid_init; mkdir -p $O
g=0; for c in frodobots-a20 frodobots-m89 spatialvid-sample13 ego4d-de54e5c6 sekai-krakow frodobots-u04; do
  ( CUDA_VISIBLE_DEVICES=$((g % 4)) $PY multi_video.py --ffmpeg $E/bin/ffmpeg --crf 30 --out $O/init_vs_r1_$c.mp4 \
      --pt $A/out/long/$TI/${c}_RANDSEG_s0_long.pt $A/out/long/$TR/${c}_RANDSEG_s0_long.pt \
      --labels "Start of run 1 (KL ODE init)" "Run 1 step 1000" 2>&1 | grep -E '^\[vid\]|Error|Traceback' ) &
  g=$((g + 1)); [ $((g % 4)) -eq 0 ] && wait
done; wait
say "VIDEOS DONE"
mkdir -p $A/out/af_init; cd $A/rec
for g in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$g $PY action_follow.py $A/out/af_init/af_${TI}_g$g.csv $g 4 $TI 2>&1 | grep -v Warn & done; wait
say "ALL DONE"
