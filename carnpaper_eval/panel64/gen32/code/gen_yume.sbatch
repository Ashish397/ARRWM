#!/bin/bash
#SBATCH --job-name=p64-gen-yume
#SBATCH --time=00:55:00
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gpus-per-node=4
#SBATCH --output=/projects/u6ye/as1748.u6ye/panel64_calib_dec20/logs/%x_%j.out
# Panel-64 framework A (random held commands, 60 s) on the 32 existing contexts (sekai-seoul replaces sekai-walk-05), final matched settings.
# usage: sbatch <this> NPART PART  -> contexts with index % NPART == PART, spread over the 4 GPUs. Inference only; writes only under panel64_calib_dec20/gen32.
set -u
NPART=${1:-1}; PART=${2:-0}
R=/projects/u6ye/as1748.u6ye/panel64_calib_dec20; G=$R/gen32; L=$R/logs/run_$SLURM_JOB_ID; mkdir -p $L
declare -a IDX CTX; n=0; while read i c; do if [ $((i % NPART)) -eq $PART ]; then IDX[$n]=$i; CTX[$n]=$c; n=$((n+1)); fi; done < $G/code/contexts32.txt
echo "START $(date -Is) part $PART/$NPART contexts $n: ${CTX[*]}"; nvidia-smi -L | head -4
O=$G/yume; mkdir -p $O
SC=/scratch/u6ye/as1748.u6ye; A=$SC/ARRWM; Y=$A/third_party/YUME; E=$SC/miniforge3/envs/arrwm/bin
export PATH=$E:$PATH HF_HOME=$SC/frodobots/hf_cache TMPDIR=/tmp PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16
export YUME_MODEL_DIR=$R/yume_model YUME_SCENE_PROMPT="A first-person view of an outdoor environment." YUME_ACTION_PREFIX=""
export YUME_VOCAB=paper1 YUME_CAPTION_ALIGN=1 YUME_TURN_NUM=4 YUME_TURN_NUMS=4 YUME_SKIP_CAPTIONER=1 YUME_LOWMEM=1 YUME_NO_FSDP=bf16 YUME_TIMING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PP=$Y:$A; [ -d $Y/_shims ] && PP=$Y/_shims:$PP; export PYTHONPATH=$PP
TE=$R/out/yume_p1video/yume_text.pt; ls -la $TE; cd $Y
one() { g=$1; c=$2; [ -s $O/yume_${c}_S.mp4 ] && return 0
  mkdir -p $O/jpg_$c $O/raw_$c; cp $G/seeds/seed65_${c}_f0.png $O/jpg_$c/ctx-$c.png
  sch=$($E/python -c "import sys; sys.path.insert(0,'$G/code'); import sched; print(','.join(sched.cmd_at('$c', k*29/16.0) for k in range(34)))")
  CUDA_VISIBLE_DEVICES=$g YUME_SEED_VIDEO=$G/streams/seed65_$c.avi YUME_CMD_SCHEDULE=$sch YUME_TE_CACHE=$TE \
    $E/torchrun --standalone --nproc_per_node=1 --master_port $((29800 + g)) $G/code/yume_sample_5b_pilot.py --seed 43 --gradient_checkpointing --train_batch_size 1 \
      --max_sample_steps 600000 --mixed_precision bf16 --allow_tf32 --t5_cpu --video_output_dir $O/raw_$c --test_data_dir ./val \
      --num_euler_timesteps 4 --rand_num_img 0.6 --jpg_dir $O/jpg_$c --rollout_segments 34 --save_final_only >> $L/yume_$c.log 2>&1
  f=$(ls $O/raw_$c/*.mp4 2>/dev/null | head -1); [ -n "$f" ] && cp "$f" $O/yume_${c}_S.mp4; echo "yume $c gpu$g $(date -u +%H:%M:%S) $([ -s $O/yume_${c}_S.mp4 ] && echo OK || echo FAIL)"; }
for g in 0 1 2 3; do ( for k in $(seq $g 4 $((n-1))); do one $g ${CTX[$k]}; [ -s $O/yume_${CTX[$k]}_S.mp4 ] || one $g ${CTX[$k]}; done ) & done; wait
echo "ALL_DONE $(date -Is) videos=$(ls $O/yume_*_S.mp4 2>/dev/null | wc -l)"
