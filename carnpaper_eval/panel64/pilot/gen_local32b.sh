#!/bin/bash
# Local generation of the random-command set (60 s, 32 contexts) for the models that are not generated on Isambard. One capped GPU job at a time.
# usage: WAIT_PID=<pid> gen_local32.sh <model> [<model> ...]   models: sana abot minwm mg3 dreamx ours
# Existing videos are skipped. A file out/gen32_STOP_<model> (or out/gen32_STOP_all) makes the queue skip that model from the next context on.
# Settings: as gen_local32.sh, except minWM uses the neutral sentence (paper 1 robot caption draws a third-person robot on non-robot contexts); motion settings stay paper 1 production.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot; B=/home/ashish/ARRWM_data/panel64_candidates_dec19; M=$P/out/queue_gen32; mkdir -p $M
LOG=$P/out/gen32_local.log; CTX=$(awk '{print $2}' $B/gen32/code/contexts32.txt)
ROBOT="a first-person view from a small delivery robot on a sidewalk in a residential street, houses and parked cars, daytime, clear weather."
MWCAP="A first-person view from a small delivery robot driving on a sidewalk street in a residential area, houses and parked cars, daytime."
[ -n "$WAIT_PID" ] && while kill -0 $WAIT_PID 2>/dev/null; do sleep 10; done
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a $LOG; }
for m in "$@"; do n=0; say "MODEL $m start"
  for c in $CTX; do
    [ -e $P/out/gen32_STOP_$m ] || [ -e $P/out/gen32_STOP_all ] && { say "$m STOP file present, skipping rest"; break; }
    case $m in
      sana)  O=$P/out/sana_pilot60_r0.4_t0.025; v=$O/sana_${c}_streaming.mp4
             [ -s $v ] || SANA_ROT=0.4 SANA_TRANS=0.025 SANA_EXTRA="--offload_text_encoder --refiner_kv_max_frames 7" $P/capped.sh 56G $M/mem_sana.txt $P/run_sana.sh $O $c > $M/last_$m.txt 2>&1 ;;
      abot)  O=$P/out/abot_p1cap; v=$O/abot_${c}_S.mp4
             [ -s $v ] || ABOT_PROMPT_TEXT="| unknown | $ROBOT" ABOT_VAE=taew2_2 ABOT_SECONDS=60 $P/capped.sh 56G $M/mem_abot.txt $P/run_abot.sh $O $c > $M/last_$m.txt 2>&1 ;;
      minwm) O=$P/out/minwm_p1step_neutral; v=$O/minwm_aligned32_${c}_S.mp4
             [ -s $v ] || MW_STEPT=0.32 MW_STEPR=3.0 PILOT_MW_SEED_LAT=4 PILOT_MW_SEED_START=20 PILOT_MW_NUMLAT=244 $P/capped.sh 56G $M/mem_minwm.txt bash $P/run_pilot.sh minwm p1step_neutral $c > $M/last_$m.txt 2>&1 ;;
      mg3)   O=$P/out/mg3_p1cap; v=$O/mg3_${c}_S.mp4
             [ -s $v ] || MG3_PROMPT_TEXT="$ROBOT" MG3_ITERS=26 PILOT_MG3_CAM_L=0.040 PILOT_MG3_CAM_R=0.030 PILOT_MG3_T5CPU=1 MG3_VAE=mg_lightvae_v2 $P/capped.sh 56G $M/mem_mg3.txt $P/run_mg3.sh $O $c > $M/last_$m.txt 2>&1 ;;
      dreamx) O=$P/out/dreamx_gen32; v=$(ls $O/*${c}_S*.mp4 $P/out/isambard_gen32/dreamx/*${c}_S*.mp4 2>/dev/null | head -1); v=${v:-$O/none_$c}
             [ -s $v ] || { DX_ROT_SPEED_L=1.0 DX_ROT_SPEED_R=0.9 $P/capped.sh 56G $M/mem_dreamx.txt bash $P/run_pilot.sh dreamx gen32 $c > $M/last_$m.txt 2>&1; v=$(ls $O/*${c}_S*.mp4 2>/dev/null | head -1); v=${v:-$O/none_$c}; } ;;
      ours)  O=$P/out/ours_ms075; v=$O/ours_${c}_S.mp4
             [ -s $v ] || OURS_MS=0.75 $P/capped.sh 56G $M/mem_ours.txt bash $P/run_pilot.sh ours ms075 $c > $M/last_$m.txt 2>&1 ;;
      *) say "unknown model $m"; break ;;
    esac
    if [ -s $v ]; then n=$((n+1)); say "$m $c OK $(ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 $v 2>/dev/null) [$n]"
    else say "$m $c FAIL $(tail -2 $M/last_$m.txt 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; fi
  done; say "MODEL $m done: $n of 32"
done; say GEN_LOCAL32_DONE
