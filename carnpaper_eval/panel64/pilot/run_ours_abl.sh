#!/bin/bash
# Ablation checkpoints on the panel: identical call to the "ours" case of run_pilot.sh / run_ours_extra.sh (unpinned, seed 0,
# pilot random-command schedule, steer OURS_MS) - the ONLY differences are the checkpoint and the output folder.
# usage: OURS_MS=0.75 run_ours_abl.sh <ckpt .lean.pt> <tag> <bundle index .json> <context id> [...]
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; A=/home/ashish/ARRWM; PY=/home/ashish/miniconda3/envs/flash/bin/python
ck=$1; tag=$2; idx=$3; shift 3; O=$P/out/abl_$tag; mkdir -p $O
for c in "$@"; do t0=$(date +%s)
  ( export ARRWM_ROOT=$A PYTHONPATH=$A ARRWM_WAN=/home/ashish/Wan2.1 ARRWM_BUNDLES=$idx
    $PY $P/ours_actions.py $O/actions_$c.json $c && cd /home/ashish/ARRWM_data/abl_eval_dec18/code &&
    $PY gen_long_true.py --ckpt $ck --tag pilot --contexts $c --action REC --action-file $O/actions_$c.json \
      --last-chunk 82 --seed 0 --carn-commit off --out $O/long --seed-chunks 3 --kv-chunks 7 --sink 0 &&
    $PY $P/ours_decode.py $O/long/pilot/${c}_REC_s0_long.pt $O/abl_${tag}_${c}_S.mp4 /home/ashish/ARRWM_data/encoded_rides ) > $O/log_$c.txt 2>&1
  echo "ABL $tag $c rc=$? $(( $(date +%s) - t0 ))s"
done
