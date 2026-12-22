#!/bin/bash
# Matrix-Game 3.0 pilot: usage run_mg3.sh <out dir> <ctx>   env: MG3_ITERS (26 = 62 s), PILOT_MG3_CAM (0.1), MG3_EXTRA_ENV
B=/home/ashish/ARRWM_data/panel64_candidates_dec19; P=$B/pilot; O=$1; c=$2; mkdir -p $O
V=/home/ashish/ARRWM/third_party/Matrix-Game/Matrix-Game-3
( cd $V && PILOT_CTX=$c MG3_VENDOR_ROOT=$V MG3_CKPT_DIR=$V/Matrix-Game-3.0 MG3_OUT=$O MG3_WINDOWS=0 MG3_DIRS=F MG3_ITERS=${MG3_ITERS:-26} \
  MG3_SEED_FMT=$B/timing/stage/frame32/seed65_${c}_f0.png MG3_PROMPT="${MG3_PROMPT_TEXT:-A first-person view of an outdoor environment.}" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false PYTHONPATH=$B/pydeps_mg3 \
  /home/ashish/miniconda3/envs/flash/bin/python -u $P/mg3_pilot.py ) > $O/log_$c.txt 2>&1
rc=$?; [ -s $O/matrixgame3_r00_F.mp4 ] && mv $O/matrixgame3_r00_F.mp4 $O/mg3_${c}_S.mp4 && mv $O/matrixgame3_r00_F.mp4.json $O/mg3_${c}_S.mp4.json
echo "PILOT mg3 $c rc=$rc video=$(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 $O/mg3_${c}_S.mp4 2>/dev/null)"
grep -E "mg3-pilot\] DONE|OutOfMemory|Error" $O/log_$c.txt | tail -2 | cut -c1-300
