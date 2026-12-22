#!/bin/bash
# usage: time_yume.sh <len 30|60> [rep]  -- YUME-5B on ONE GPU (torchrun 1 rank, T5 on CPU, CPU offload), forward command, sekai-walk-02 frame 32
T=/home/ashish/ARRWM_data/panel64_candidates_dec19/timing; A=/home/ashish/ARRWM; FL=/home/ashish/miniconda3/envs/flash/bin
L=$1; rep=${2:-1}; seg=17; [ $L = 60 ] && seg=34
O=$T/out/yume_${L}s_r$rep; mkdir -p $O/raw
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 1; done ) > $O/mem.txt 2>/dev/null &
MP=$!
t0=$(date +%s.%N)
( cd $A/third_party/YUME && YUME_MODEL_DIR=$PWD/Yume-5B-720P YUME_SKIP_CAPTIONER=1 YUME_SCENE_PROMPT='A first-person view of an outdoor environment.' YUME_ACTION_PREFIX="" \
  YUME_ACTION_KEYS=W YUME_ACTION_MOUSE=· YUME_ACTION_DISTANCE=4 YUME_ACTION_TURN=0 YUME_ACTION_ROTATION=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD:$A TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 \
  $FL/torchrun --standalone --nproc_per_node=1 fastvideo/sample/sample_5b.py --seed 43 --gradient_checkpointing --train_batch_size 1 \
  --max_sample_steps 600000 --mixed_precision bf16 --allow_tf32 --t5_cpu --use_cpu_offload --video_output_dir $O/raw --test_data_dir ./val \
  --num_euler_timesteps 4 --rand_num_img 0.6 --jpg_dir $T/stage/yume_jpg --rollout_segments $seg --save_final_only ) > $O/run.log 2>&1
rc=$?
t1=$(date +%s.%N); kill $MP 2>/dev/null
peak=$(sort -n $O/mem.txt | tail -1); vid=$(ls $O/raw/*.mp4 2>/dev/null | head -1); fr=""
[ -n "$vid" ] && fr=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets,r_frame_rate,width,height -of csv=p=0 "$vid" 2>/dev/null)
echo "RESULT model=yume len=$L rep=$rep ctx=sekai-walk-02 cmd=F rc=$rc outer_wall=$(echo "$t1 - $t0" | bc | cut -c1-7)s peak_mem_MiB=$peak video[w,h,fps,frames]=$fr sidecar=none" | tee -a $T/results.txt
