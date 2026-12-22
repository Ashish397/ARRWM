#!/bin/bash
# Our model on a context outside the locked panel32 seed-bundle index. Same call as the "ours" case of run_pilot.sh (flagship s800, unpinned,
# pilot random-command schedule); the only difference is the seed-bundle index, given as the first argument.
# usage: OURS_MS=0.75 run_ours_extra.sh <bundle index .json> <tag> <context id> [...]
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; A=/home/ashish/ARRWM; PY=/home/ashish/miniconda3/envs/flash/bin/python
idx=$1; tag=$2; shift 2; O=$P/out/ours_$tag; mkdir -p $O
for c in "$@"; do t0=$(date +%s)
  ( export ARRWM_ROOT=$A PYTHONPATH=$A ARRWM_WAN=/home/ashish/Wan2.1 ARRWM_BUNDLES=$idx
    $PY $P/ours_actions.py $O/actions_$c.json $c && cd /home/ashish/ARRWM_data/abl_eval_dec18/code &&
    $PY gen_long_true.py --ckpt /home/ashish/ARRWM_data/abl_eval_dec18/ckpt/flagship_s800.lean.pt --tag pilot --contexts $c --action REC --action-file $O/actions_$c.json \
      --last-chunk 82 --seed 0 --carn-commit off --out $O/long --seed-chunks 3 --kv-chunks 7 --sink 0 &&
    $PY $P/ours_decode.py $O/long/pilot/${c}_REC_s0_long.pt $O/ours_${c}_S.mp4 /home/ashish/ARRWM_data/encoded_rides ) > $O/log_$c.txt 2>&1
  echo "PILOT ours $tag $c rc=$? $(( $(date +%s) - t0 ))s video=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 $O/ours_${c}_S.mp4 2>/dev/null)"
done
