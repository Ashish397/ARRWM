#!/bin/bash
# Calibration target from OUR model: 6-s constant-command rollouts from the seed (paper-1 protocol), four contexts,
# commands F L R FL FR at steer OURS_MS (0.75) / throttle 0.5, plus a second sampling seed for F. Same generation path as the pilot.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; A=/home/ashish/ARRWM; PY=/home/ashish/miniconda3/envs/flash/bin/python
S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"; O=$P/out/calib_ours; mkdir -p $O
while [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 5; done
export ARRWM_ROOT=$A PYTHONPATH=$A ARRWM_WAN=/home/ashish/Wan2.1 ARRWM_BUNDLES=$A/analysis/panel32_v3/seed_bundles_local/panel32_seed_bundles.json
for job in F:0 L:0 R:0 FL:0 FR:0 F:1; do
  d=${job%%:*}; sd=${job##*:}; D=$O/${d}_s$sd; mkdir -p $D
  $PY - "$D/actions.json" $d $S <<'PY'
import json, os, sys
M = 0.5; MS = float(os.environ.get("OURS_MS", "0.75")); Dg = M / 2 ** 0.5; DS = MS / 2 ** 0.5
ACT = {"F": (M, 0.0), "FR": (Dg, DS), "R": (0.0, MS), "L": (0.0, -MS), "FL": (Dg, -DS)}
json.dump({c: [list(ACT[sys.argv[2]])] * 8 for c in sys.argv[3:]}, open(sys.argv[1], "w"))
PY
  ( cd /home/ashish/ARRWM_data/abl_eval_dec18/code && $PY gen_long_true.py --ckpt /home/ashish/ARRWM_data/abl_eval_dec18/ckpt/flagship_s800.lean.pt --tag calib --contexts $S \
      --action REC --action-file $D/actions.json --last-chunk 10 --seed $sd --carn-commit off --out $D/long --seed-chunks 3 --kv-chunks 7 --sink 0 ) > $D/log_gen.txt 2>&1
  for c in $S; do ( cd /home/ashish/ARRWM_data/abl_eval_dec18/code && $PY $P/ours_decode.py $D/long/calib/${c}_REC_s${sd}_long.pt $D/ours_${c}_${d}.mp4 /home/ashish/ARRWM_data/encoded_rides ) >> $D/log_dec.txt 2>&1; done
  echo "calib_ours $d seed $sd: $(ls $D/*.mp4 2>/dev/null | wc -l) videos, $(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 $D/ours_sekai-walk-02_${d}.mp4 2>/dev/null) frames"
done
echo CALIB_OURS_DONE
