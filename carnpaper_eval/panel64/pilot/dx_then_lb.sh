#!/bin/bash
# 1) DreamX instrumented 60-s timing run on one seed. 2) LingBot retune on four seeds. One after the other (one GPU job at a time).
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot
bash $P/run_pilot.sh dreamx timing sekai-walk-02
grep -h -E "pilot-timing|it/s\]|s/it\]" $P/out/dreamx_timing/log_sekai-walk-02.txt | tr '\r' '\n' | grep -E "pilot-timing|100%" | tail -8 | cut -c1-200
echo DREAMX_TIMING_DONE
PILOT_LB_STEPR_L=0.72 PILOT_LB_STEPR_R=0.95 bash $P/lingbot_four.sh m2
