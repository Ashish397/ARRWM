#!/bin/bash
# Turn calibration, paper-1 protocol: 6-s constant command from the seed, four contexts x (pure turn + forward diagonal) = 8 rollouts
# per side per step, Pi3X yaw readout appended to out/calib_pi3x.csv.   usage: calib_turn.sh <lingbot|mg2|dreamx|sana|mg3> <L|R|LR> <step> [...]
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; S="sekai-walk-02 spatialvid-sample13 ego4d-fe3d59ac frodobots-u31"
m=$1; side=$2; shift 2
while [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 5; done
case $side in L) dirs="L FL";; R) dirs="R FR";; *) dirs="L FL R FR";; esac
for step in "$@"; do args=""
  for d in $dirs; do tag=calib_${d}_$step
    case $m in
      lingbot) O=$P/out/lingbot_$tag; pat="lingbot_%s_$d.mp4"; mkdir -p $O      # the unchanged paper-1 runner: native held commands, one load for four contexts
        ( cd /home/ashish/ARRWM/third_party/lingbot-world-v2 && AF_ROOT=/home/ashish/ARRWM EVAL_REAL_FRAME=32 LB_WINDOWS=$(echo $S | tr ' ' ':') LB_DIRS=$d LB_OUT=$O \
          LB_SEED_DIR=/home/ashish/ARRWM_data/panel64_candidates_dec19/timing/stage/frame32 LB_FRAMES=97 LB_STEPR=$step LB_CAP='A first-person view of an outdoor environment.' LB_OFFLOAD=1 \
          PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /home/ashish/miniconda3/envs/flash/bin/python /home/ashish/ARRWM/code_release/baselines/lingbot_runner.py ) > $O/log.txt 2>&1; grep -c "saved" $O/log.txt ;;
      mg2) O=$P/out/mg2_$tag; pat="matrixgame_%s_S.mp4"
        PILOT_CONST_CMD=$d PILOT_MG_NUMLAT=38 PILOT_MG_CAM=$step bash $P/run_pilot.sh mg2 $tag $S | tail -4 ;;
      dreamx) O=$P/out/dreamx_$tag; pat="dreamx_%s_S.mp4"
        PILOT_CONST_CMD=$d PILOT_DX_NLAT=25 DX_ROT_SPEED=$step bash $P/run_pilot.sh dreamx $tag "$(echo $S | tr ' ' ',')" | tail -2 ;;
      sana) O=$P/out/sana_$tag; pat="sana_%s_streaming.mp4"; declare -A K=([L]=a [R]=d [FL]=aw [FR]=dw)
        for c in $S; do [ -s $O/sana_${c}_streaming.mp4 ] || SANA_SECONDS=6 SANA_ACTION=${K[$d]}-96 SANA_ROT=$step SANA_TRANS=${SANA_TRANS:-0.025} \
          SANA_EXTRA="--offload_text_encoder --refiner_kv_max_frames 7" $P/run_sana.sh $O $c | tail -1; done ;;
      mg3) O=$P/out/mg3_$tag; pat="mg3_%s_S.mp4"
        for c in $S; do PILOT_CONST_CMD=$d MG3_ITERS=3 PILOT_MG3_CAM=$step $P/run_mg3.sh $O $c | tail -1; done ;;
    esac
    for c in $S; do v=$O/$(printf "$pat" $c); [ -s $v ] && args="$args ${m}_step$step:$c:$d:$v:0" || echo "MISSING $v"; done
  done
  [ -n "$args" ] && /home/ashish/miniconda3/envs/sana_wm_eval/bin/python $P/pi3x_readout.py $P/out/calib_pi3x.csv 6 $args 2>&1 | grep -v -i warn | tail -18
done
echo CALIB_TURN_DONE $m $side "$@"
