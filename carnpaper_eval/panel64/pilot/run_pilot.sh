#!/bin/bash
# usage: run_pilot.sh <ours|lingbot|mg2|minwm|dreamx> <tag> <context id> [...]   60-s rollouts under the pilot random-command schedule.
# Turn settings come from the environment (LB_STEPR deg/frame, MW_STEPR deg/latent, MG_CAM, DX_TRAJ_SPEED, OURS_M); unset = release setting.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; T=/home/ashish/ARRWM_data/panel64_candidates_dec19/timing
A=/home/ashish/ARRWM; PY=/home/ashish/miniconda3/envs/flash/bin/python; CAP=${PILOT_CAP:-A first-person view of an outdoor environment.}
m=$1; tag=$2; shift 2; O=$P/out/${m}_$tag; mkdir -p $O
for c in "$@"; do
  t0=$(date +%s)
  case $m in
    lingbot) ( cd $A/third_party/lingbot-world-v2 && AF_ROOT=$A EVAL_REAL_FRAME=32 LB_WINDOWS=$c LB_DIRS=S LB_OUT=$O LB_SEED_DIR=$T/stage/frame32 LB_FRAMES=${PILOT_LB_FRAMES:-973} LB_SEED=${PILOT_SEED:-1} \
        LB_CAP="$CAP" LB_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $P/launch.py lingbot $A/code_release/baselines/lingbot_runner.py ) > $O/log_$c.txt 2>&1 ;;
    mg2) ( cd $A/third_party/Matrix-Game/Matrix-Game-2 && PYTHONPATH=$PWD MG_VENDOR_ROOT=$PWD AF_ROOT=$A EVAL_REAL_FRAME=32 MG_WINDOWS=$c MG_DIRS=S MG_NUMLAT=${PILOT_MG_NUMLAT:-375} \
        MG_OUT=$O MG_SEED_FMT="$T/stage/frame32/seed65_{wi}_f0.png" MG_SEED=${PILOT_SEED:-0} MG_CAM=0.1 MG_KDIM=4 $PY $P/launch.py mg2 $A/code_release/baselines/matrixgame_runner.py ) > $O/log_$c.txt 2>&1 ;;
    minwm) ( cd $A/third_party/minWM && env AF_ROOT=$A TMPDIR=/tmp EVAL_REAL_FRAME=32 MW_CPU_T5=1 MW_CHUNK_DECODE=8 MW_SEED_FMT="$T/stage/streams/seed65_{wi}.avi" \
        MW_SEED_LAT=${PILOT_MW_SEED_LAT:-8} MW_SEED_START=${PILOT_MW_SEED_START:-4} MW_STAGE=dmd MW_WINDOWS=$c MW_DIRS=S MW_NUMLAT=${PILOT_MW_NUMLAT:-248} MW_TAG=_aligned32 MW_OUT=$O MW_CAP="$CAP" \
        PYTHONPATH=$A/third_party/minWM $PY $P/launch.py minwm $T/minwm_runner_cpuframes.py ) > $O/log_$c.txt 2>&1 ;;
    dreamx) ( cd $A/third_party/DreamX-World && DX_WINDOWS=$c DX_OUT=$O DX_SEED_DIR=$T/stage/frame32 DX_NLAT=${PILOT_DX_NLAT:-243} DX_CAP="$CAP" $PY $P/dreamx_pilot.py ) > $O/log_$c.txt 2>&1 ;;
    ours) ( export ARRWM_ROOT=$A PYTHONPATH=$A ARRWM_WAN=/home/ashish/Wan2.1 ARRWM_BUNDLES=$A/analysis/panel32_v3/seed_bundles_local/panel32_seed_bundles.json
        $PY $P/ours_actions.py $O/actions_$c.json $c && cd /home/ashish/ARRWM_data/abl_eval_dec18/code &&
        $PY gen_long_true.py --ckpt /home/ashish/ARRWM_data/abl_eval_dec18/ckpt/flagship_s800.lean.pt --tag pilot --contexts $c --action REC --action-file $O/actions_$c.json \
          --last-chunk 82 --seed 0 --carn-commit off --out $O/long --seed-chunks 3 --kv-chunks 7 --sink 0 &&
        $PY $P/ours_decode.py $O/long/pilot/${c}_REC_s0_long.pt $O/ours_${c}_S.mp4 /home/ashish/ARRWM_data/encoded_rides ) > $O/log_$c.txt 2>&1 ;;
    yume) seg=${YUME_SEGS:-34}; mkdir -p $O/jpg_$c $O/raw_$c; cp $T/stage/frame32/seed65_${c}_f0.png $O/jpg_$c/ctx-$c.png
        if [ -n "$YUME_VIDEO_START" ]; then export YUME_SEED_VIDEO=$T/stage/streams/seed65_$c.avi; else unset YUME_SEED_VIDEO; fi   # 33 real frames as history
        sch=$($PY -c "import sys; sys.path.insert(0,'$P'); import sched; print(','.join(sched.cmd_at('$c', k*29/16.0) for k in range($seg)))")
        te=$P/out/yume_text_tn${YUME_TURN_NUM:-4}${YUME_VOCAB:+_$YUME_VOCAB}.pt    # text embeddings from a short separate process; the generation process never loads T5
        [ -s $te ] || ( cd $A/third_party/YUME && YUME_MODEL_DIR=$PWD/Yume-5B-720P YUME_SCENE_PROMPT="$CAP" YUME_ACTION_PREFIX="" YUME_TURN_NUMS=${YUME_TURN_NUM:-4} \
          PYTHONPATH=$PWD:$A TOKENIZERS_PARALLELISM=false $PY $P/yume_text_embed.py $te ) > $O/log_text_$c.txt 2>&1
        ( cd $A/third_party/YUME && YUME_MODEL_DIR=$PWD/Yume-5B-720P YUME_SKIP_CAPTIONER=1 YUME_SCENE_PROMPT="$CAP" YUME_ACTION_PREFIX="" YUME_CMD_SCHEDULE=$sch \
          YUME_TE_CACHE=$te YUME_LOWMEM=1 YUME_TURN_NUM=${YUME_TURN_NUM:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD:$A TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 \
          /home/ashish/miniconda3/envs/flash/bin/torchrun --standalone --nproc_per_node=1 $P/yume_sample_5b_pilot.py --seed 43 --gradient_checkpointing --train_batch_size 1 \
          --max_sample_steps 600000 --mixed_precision bf16 --allow_tf32 --t5_cpu ${YUME_OFFLOAD:+--use_cpu_offload} --video_output_dir $O/raw_$c --test_data_dir ./val \
          --num_euler_timesteps 4 --rand_num_img 0.6 --jpg_dir $O/jpg_$c --rollout_segments $seg --save_final_only ) > $O/log_$c.txt 2>&1
        r=$?; f=$(ls $O/raw_$c/*.mp4 2>/dev/null | head -1); [ -n "$f" ] && ln -sf "$f" $O/yume_${c}_S.mp4; ( exit $r ) ;;
  esac; rc=$?
  v=$(ls $O/*${c}_S.mp4 2>/dev/null | head -1)
  echo "PILOT $m $tag $c rc=$rc $(( $(date +%s) - t0 ))s video=$( [ -n "$v" ] && ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets,r_frame_rate,width,height -of csv=p=0 "$v")" | tee -a $P/pilot_log.txt
done
