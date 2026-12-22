#!/bin/bash
# YUME with ONE fixed scene sentence for every context (user decision 2026-12-21: no per-image captions for any model).
# usage: run_yume_fixed.sh <tag> <context> [...]
# Same generation call as run_yume_cap.sh and as the Isambard job gen32/code/gen1_yume.sbatch; the scene slot is the fixed sentence below
# and the text embedding (out/yume_text_tn4_paper1.pt, made for the same wording on 2026-12-20) is shared by all contexts.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; T=/home/ashish/ARRWM_data/panel64_candidates_dec19/timing
A=/home/ashish/ARRWM; PY=/home/ashish/miniconda3/envs/flash/bin/python
CAP="A first-person view of an outdoor environment."
tag=$1; shift; O=$P/out/yume_$tag; mkdir -p $O; seg=34; te=$P/out/yume_text_tn4_paper1.pt
[ -s $te ] || { echo "PILOT yume $tag TEXT_EMBED_MISSING $te"; exit 1; }
for c in "$@"; do t0=$(date +%s)
  mkdir -p $O/jpg_$c $O/raw_$c; cp $T/stage/frame32/seed65_${c}_f0.png $O/jpg_$c/ctx-$c.png
  export YUME_SEED_VIDEO=$T/stage/streams/seed65_$c.avi                                        # 33 real frames as history
  sch=$($PY -c "import sys; sys.path.insert(0,'$P'); import sched; print(','.join(sched.cmd_at('$c', k*29/16.0) for k in range($seg)))")
  ( cd $A/third_party/YUME && YUME_MODEL_DIR=$PWD/Yume-5B-720P YUME_SKIP_CAPTIONER=1 YUME_SCENE_PROMPT="$CAP" YUME_ACTION_PREFIX="" YUME_CMD_SCHEDULE=$sch \
    YUME_VOCAB=paper1 YUME_CAPTION_ALIGN=1 YUME_SWAP=1 YUME_NO_FSDP=bf16 \
    YUME_TE_CACHE=$te YUME_LOWMEM=1 YUME_TURN_NUM=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD:$A TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 \
    /home/ashish/miniconda3/envs/flash/bin/torchrun --standalone --nproc_per_node=1 $P/yume_sample_5b_pilot.py --seed 43 --gradient_checkpointing --train_batch_size 1 \
    --max_sample_steps 600000 --mixed_precision bf16 --allow_tf32 --t5_cpu --video_output_dir $O/raw_$c --test_data_dir ./val \
    --num_euler_timesteps 4 --rand_num_img 0.6 --jpg_dir $O/jpg_$c --rollout_segments $seg --save_final_only ) > $O/log_$c.txt 2>&1
  rc=$?; f=$(ls $O/raw_$c/*.mp4 2>/dev/null | head -1); [ -n "$f" ] && ln -sf "$f" $O/yume_${c}_S.mp4
  echo "PILOT yume $tag $c rc=$rc $(( $(date +%s) - t0 ))s video=$( [ -n "$f" ] && ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets,r_frame_rate,width,height -of csv=p=0 "$f")"
done
