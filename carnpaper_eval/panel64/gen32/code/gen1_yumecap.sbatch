#!/bin/bash
#SBATCH --job-name=p64-gen-yumecap
#SBATCH --time=00:55:00
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus=1
#SBATCH --output=/projects/u6ye/as1748.u6ye/panel64_calib_dec20/logs/%x_%j.out
# Panel-64 framework A (random held commands, 60 s) on the 32 existing contexts (sekai-seoul replaces sekai-walk-05), final matched settings.
# usage: sbatch <this> NPART PART  -> contexts with index % NPART == PART, spread over the 4 GPUs. Inference only; writes only under panel64_calib_dec20/gen32.
set -u
NPART=${1:-1}; PART=${2:-0}
R=/projects/u6ye/as1748.u6ye/panel64_calib_dec20; G=$R/gen32; L=$R/logs/run_$SLURM_JOB_ID; mkdir -p $L
declare -a IDX CTX; n=0; while read i c; do if [ $((i % NPART)) -eq $PART ]; then IDX[$n]=$i; CTX[$n]=$c; n=$((n+1)); fi; done < $G/code/contexts32.txt
echo "START $(date -Is) part $PART/$NPART contexts $n: ${CTX[*]}"; nvidia-smi -L | head -4
O=$G/yume_cap; mkdir -p $O
# YUME as paper 1's production job ran it (sbatch/yume_full.sbatch, no --prompt): InternVL3-2B-Instruct writes a description of each seed image,
# which is appended to every action caption. Caption and text embeddings are made per context before generation; the job stops if the caption step fails.
SC=/scratch/u6ye/as1748.u6ye; A=$SC/ARRWM; Y=$A/third_party/YUME; E=$SC/miniforge3/envs/arrwm/bin
export PATH=$E:$PATH HF_HOME=$SC/frodobots/hf_cache TMPDIR=/tmp PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16
export YUME_MODEL_DIR=$R/yume_model YUME_ACTION_PREFIX=""
export YUME_VOCAB=paper1 YUME_CAPTION_ALIGN=1 YUME_TURN_NUM=4 YUME_TURN_NUMS=4 YUME_SKIP_CAPTIONER=1 YUME_LOWMEM=1 YUME_NO_FSDP=bf16 YUME_TIMING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PP=$Y:$A; [ -d $Y/_shims ] && PP=$Y/_shims:$PP; export PYTHONPATH=$PP
cd $Y
args=""; for k in $(seq 0 $((n-1))); do c=${CTX[$k]}; [ -s $O/caption_$c.json ] || args="$args $c=$G/seeds/seed65_${c}_f0.png"; done
if [ -n "$args" ]; then for a in $args; do c=${a%%=*}; HF_HUB_OFFLINE=1 $E/python $G/code/yume_caption.py $R/internvl3_2b $O/caption_$c.json $a >> $L/caption.log 2>&1; done; fi
for k in $(seq 0 $((n-1))); do c=${CTX[$k]}; [ -s $O/caption_$c.json ] || { echo "CAPTION_FAIL $c"; tail -5 $L/caption.log | cut -c1-300; exit 3; }; done
grep -h "^CAPTION " $L/caption.log | cut -c1-400
one() { g=$1; c=$2; [ -s $O/yume_${c}_S.mp4 ] && return 0
  mkdir -p $O/jpg_$c $O/raw_$c; cp $G/seeds/seed65_${c}_f0.png $O/jpg_$c/ctx-$c.png
  export YUME_SCENE_PROMPT="$($E/python -c "import json,sys; sys.stdout.write(json.load(open('$O/caption_$c.json'))['$c']['caption'])")"
  [ -n "$YUME_SCENE_PROMPT" ] || { echo "yume $c EMPTY_CAPTION"; return 1; }
  [ -s $O/te_$c.pt ] || $E/python $G/code/yume_text_embed.py $O/te_$c.pt >> $L/yume_$c.log 2>&1
  [ -s $O/te_$c.pt ] || { echo "yume $c TEXT_EMBED_FAIL"; return 1; }
  sch=$($E/python -c "import sys; sys.path.insert(0,'$G/code'); import sched; print(','.join(sched.cmd_at('$c', k*29/16.0) for k in range(34)))")
  YUME_SEED_VIDEO=$G/streams/seed65_$c.avi YUME_CMD_SCHEDULE=$sch YUME_TE_CACHE=$O/te_$c.pt \
    $E/torchrun --standalone --nproc_per_node=1 --master_port $((20000 + SLURM_JOB_ID % 20000)) $G/code/yume_sample_5b_pilot.py --seed 43 --gradient_checkpointing --train_batch_size 1 \
      --max_sample_steps 600000 --mixed_precision bf16 --allow_tf32 --t5_cpu --video_output_dir $O/raw_$c --test_data_dir ./val \
      --num_euler_timesteps 4 --rand_num_img 0.6 --jpg_dir $O/jpg_$c --rollout_segments 34 --save_final_only >> $L/yume_$c.log 2>&1
  f=$(ls $O/raw_$c/*.mp4 2>/dev/null | head -1); [ -n "$f" ] && cp "$f" $O/yume_${c}_S.mp4; echo "yume $c gpu$g $(date -u +%H:%M:%S) $([ -s $O/yume_${c}_S.mp4 ] && echo OK || echo FAIL)"; }
for g in 0; do ( for k in $(seq 0 $((n-1))); do one $g ${CTX[$k]}; [ -s $O/yume_${CTX[$k]}_S.mp4 ] || one $g ${CTX[$k]}; done ) & done; wait
echo "ALL_DONE $(date -Is) videos=$(ls $O/yume_*_S.mp4 2>/dev/null | wc -l)"
