#!/bin/bash
# YUME with the release-default per-image caption (paper 1's production setup, sbatch/yume_full.sbatch): usage run_yume_cap.sh <tag> <context> [...]
# Same generation call as the yume case of run_pilot.sh; only the scene description changes: InternVL3-2B-Instruct's caption of the seed frame
# (made by yume_caption.py in a short separate process) replaces the fixed sentence. Text embeddings are made per context.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; T=/home/ashish/ARRWM_data/panel64_candidates_dec19/timing
A=/home/ashish/ARRWM; PY=/home/ashish/miniconda3/envs/flash/bin/python; W=/home/ashish/ARRWM_data/panel64_candidates_dec19/weights_internvl3_2b
tag=$1; shift; O=$P/out/yume_$tag; mkdir -p $O; seg=${YUME_SEGS:-34}
for c in "$@"; do t0=$(date +%s)
  [ -s $O/caption_$c.json ] || HF_HUB_OFFLINE=1 $PY $P/yume_caption.py $W $O/caption_$c.json $c=$T/stage/frame32/seed65_${c}_f0.png > $O/log_caption_$c.txt 2>&1
  [ -s $O/caption_$c.json ] || { echo "PILOT yume $tag $c CAPTION_FAIL $(tail -1 $O/log_caption_$c.txt | cut -c1-200)"; continue; }
  CAP="$($PY -c "import json,sys; sys.stdout.write(json.load(open('$O/caption_$c.json'))['$c']['caption'])")"
  [ -n "$CAP" ] || { echo "PILOT yume $tag $c EMPTY_CAPTION"; continue; }
  mkdir -p $O/jpg_$c $O/raw_$c; cp $T/stage/frame32/seed65_${c}_f0.png $O/jpg_$c/ctx-$c.png
  export YUME_SEED_VIDEO=$T/stage/streams/seed65_$c.avi                                        # 33 real frames as history
  sch=$($PY -c "import sys; sys.path.insert(0,'$P'); import sched; print(','.join(sched.cmd_at('$c', k*29/16.0) for k in range($seg)))")
  te=$O/te_$c.pt
  [ -s $te ] || ( cd $A/third_party/YUME && YUME_MODEL_DIR=$PWD/Yume-5B-720P YUME_SCENE_PROMPT="$CAP" YUME_ACTION_PREFIX="" YUME_TURN_NUMS=4 YUME_VOCAB=paper1 \
    PYTHONPATH=$PWD:$A TOKENIZERS_PARALLELISM=false $PY $P/yume_text_embed.py $te ) > $O/log_text_$c.txt 2>&1
  [ -s $te ] || { echo "PILOT yume $tag $c TEXT_EMBED_FAIL"; continue; }
  ( cd $A/third_party/YUME && YUME_MODEL_DIR=$PWD/Yume-5B-720P YUME_SKIP_CAPTIONER=1 YUME_SCENE_PROMPT="$CAP" YUME_ACTION_PREFIX="" YUME_CMD_SCHEDULE=$sch \
    YUME_VOCAB=paper1 YUME_CAPTION_ALIGN=1 YUME_SWAP=1 YUME_NO_FSDP=bf16 \
    YUME_TE_CACHE=$te YUME_LOWMEM=1 YUME_TURN_NUM=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD:$A TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 \
    /home/ashish/miniconda3/envs/flash/bin/torchrun --standalone --nproc_per_node=1 $P/yume_sample_5b_pilot.py --seed 43 --gradient_checkpointing --train_batch_size 1 \
    --max_sample_steps 600000 --mixed_precision bf16 --allow_tf32 --t5_cpu --video_output_dir $O/raw_$c --test_data_dir ./val \
    --num_euler_timesteps 4 --rand_num_img 0.6 --jpg_dir $O/jpg_$c --rollout_segments $seg --save_final_only ) > $O/log_$c.txt 2>&1
  rc=$?; f=$(ls $O/raw_$c/*.mp4 2>/dev/null | head -1); [ -n "$f" ] && ln -sf "$f" $O/yume_${c}_S.mp4
  echo "PILOT yume $tag $c rc=$rc $(( $(date +%s) - t0 ))s video=$( [ -n "$f" ] && ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets,r_frame_rate,width,height -of csv=p=0 "$f")"
done
