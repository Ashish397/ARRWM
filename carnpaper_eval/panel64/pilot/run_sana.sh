#!/bin/bash
# SANA-WM streaming pilot: one context, commands from sched.py via the vendor's action string
# (w forward, a/d yaw left/right, "none" idle), fp4/fp4 (the only mode the vendor lists as fitting 32 GB).
# usage: run_sana.sh <out dir> <ctx>     env: SANA_SECONDS (60), SANA_ROT (vendor default 0.6 deg/frame), SANA_EXTRA (extra flags)
B=/home/ashish/ARRWM_data/panel64_candidates_dec19; P=$B/pilot; O=$1; c=$2; sec=${SANA_SECONDS:-60}
mkdir -p $O; PY=/home/ashish/miniconda3/envs/sana_wm_eval/bin/python
act=$(cd $P && /home/ashish/miniconda3/envs/flash/bin/python -c "
import sched
K = {'F': 'w', 'L': 'a', 'R': 'd', 'FL': 'aw', 'FR': 'dw', 'N': 'none'}
n = int($sec * 16); out = []; t = 0
while t < n:
    k = K[sched.cmd_at('$c', t / 16.0)]; m = min(96 - t % 96, n - t)
    out.append(f'{k}-{m}'); t += m
print(','.join(out))")
[ -n "$SANA_ACTION" ] && act=$SANA_ACTION        # constant-command calibration rollouts
printf "%s" "${SANA_PROMPT_TEXT:-A first-person view of an outdoor environment.}" > $O/prompt_$c.txt
echo "[run_sana] $c action=$act" | tee $O/log_$c.txt
cd $B/vendor_sana/Sana && env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 \
  $PY inference_video_scripts/wm/inference_sana_wm_streaming.py \
  --image ${SANA_SEED_PNG:-$B/timing/stage/frame32/seed65_${c}_f0.png} --prompt $O/prompt_$c.txt --action "$act" \
  --rotation_speed_deg ${SANA_ROT:-0.6} --translation_speed ${SANA_TRANS:-0.025} --num_frames $((sec * 16 + 1)) --streaming_root $B/weights/SANA-WM_streaming --config $B/vendor_sana/Sana/configs/sana_wm/sana_wm_streaming_1600m_720p.yaml \
  --stage1_precision fp4 --refiner_precision fp4 --output_dir $O --name sana_$c --seed ${SANA_SEED:-42} --benchmark_json $O/bench_$c.json $SANA_EXTRA >> $O/log_$c.txt 2>&1
echo "PILOT sana $c rc=$? video=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 $O/sana_${c}_streaming.mp4 2>/dev/null)"
