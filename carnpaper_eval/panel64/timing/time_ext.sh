#!/bin/bash
# usage: time_ext.sh <model> <len tag: 30|60> <context id> <command>   -> one rollout, outer wall + peak GPU memory + sidecar
# Timing only: same runner settings as the panel32 v3 videos (see model_selection/local_runner_map notes), length changed for 60 s.
T=/home/ashish/ARRWM_data/panel64_candidates_dec19/timing
A=/home/ashish/ARRWM; PY=/home/ashish/miniconda3/envs/flash/bin/python
m=$1; L=$2; ctx=$3; cmd=$4; rep=${5:-1}
CAP='A first-person view of an outdoor environment.'
O=$T/out/${m}${TAG:-}_${L}s_r$rep; mkdir -p $O
log=$O/run_${ctx}_${cmd}.log
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > $O/mem_${ctx}_${cmd}.txt 2>/dev/null &
MP=$!
t0=$(date +%s.%N)
case $m in
  lingbot) n=493; [ $L = 60 ] && n=973
    ( cd $A/third_party/lingbot-world-v2 && AF_ROOT=$A EVAL_REAL_FRAME=32 LB_WINDOWS=$ctx LB_DIRS=$cmd LB_OUT=$O LB_SEED_DIR=$T/stage/frame32 LB_FRAMES=$n \
      LB_CAP="$CAP" LB_OFFLOAD=${LB_OFFLOAD_SET:-0} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $A/code_release/baselines/lingbot_runner.py ) > $log 2>&1 ;;
  dreamx) n=123; [ $L = 60 ] && n=243
    ( cd $A/third_party/DreamX-World && AF_ROOT=$A EVAL_REAL_FRAME=32 DX_WINDOWS=$ctx DX_DIRS=$cmd DX_OUT=$O DX_SEED_DIR=$T/stage/frame32 DX_NLAT=$n \
      DX_CAP="$CAP" DX_PYTHON=$PY $PY $A/code_release/baselines/dreamx_runner.py ) > $log 2>&1 ;;
  matrixgame2) n=189; [ $L = 60 ] && n=375
    ( cd $A/third_party/Matrix-Game/Matrix-Game-2 && PYTHONPATH=$PWD MG_VENDOR_ROOT=$PWD AF_ROOT=$A EVAL_REAL_FRAME=32 MG_WINDOWS=$ctx MG_DIRS=$cmd MG_NUMLAT=$n \
      MG_OUT=$O MG_SEED_FMT="$T/stage/frame32/seed65_{wi}_f0.png" MG_SEED=0 MG_CAM=0.1 MG_KDIM=4 $PY $A/code_release/baselines/matrixgame_runner.py ) > $log 2>&1 ;;
  minwm) n=128; [ $L = 60 ] && n=248
    ( cd $A/third_party/minWM && env AF_ROOT=$A TMPDIR=/tmp EVAL_REAL_FRAME=32 MW_CPU_T5=1 MW_CHUNK_DECODE=8 MW_SEED_FMT="$T/stage/streams/seed65_{wi}.avi" \
      MW_SEED_LAT=8 MW_SEED_START=4 MW_STAGE=dmd MW_MODEL_LABEL='minWM Wan2.1-1.3B Action2V 4-step DMD' MW_WINDOWS=$ctx MW_DIRS=$cmd MW_NUMLAT=$n MW_TAG=_aligned32 \
      MW_OUT=$O MW_CAP="$CAP" PYTHONPATH=$A/third_party/minWM $PY ${MW_RUNNER:-$A/third_party/minWM/minwm_runner.py} ) > $log 2>&1 ;;
esac
rc=$?
t1=$(date +%s.%N); kill $MP 2>/dev/null
peak=$(sort -n $O/mem_${ctx}_${cmd}.txt | tail -1)
vid=$(ls $O/*.mp4 2>/dev/null | head -1)
fr=""; [ -n "$vid" ] && fr=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets,r_frame_rate,width,height -of csv=p=0 "$vid" 2>/dev/null)
side=$(ls $O/*.json 2>/dev/null | head -1); sc=""
[ -n "$side" ] && sc=$($PY -c "import json,sys;d=json.load(open(sys.argv[1]));print({k:d[k] for k in d if 'second' in k or 'time' in k})" "$side" 2>/dev/null)
echo "RESULT model=$m${TAG:-} len=$L rep=$rep ctx=$ctx cmd=$cmd rc=$rc outer_wall=$(echo "$t1 - $t0" | bc | cut -c1-7)s peak_mem_MiB=$peak video[w,h,fps,frames]=$fr sidecar=$sc" | tee -a $T/results.txt
