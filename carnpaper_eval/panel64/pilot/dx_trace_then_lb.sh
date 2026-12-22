#!/bin/bash
# DreamX load diagnosis (stack dumps every 3 s; expected to be stopped by the scope's own cap), in its own scope; then LingBot retune in a second scope.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot
PILOT_TRACE_EVERY=3 PYTHONUNBUFFERED=1 $P/capped.sh 56G $P/out/dreamx_trace/memtrace.txt bash $P/run_pilot.sh dreamx trace sekai-walk-02
echo DREAMX_TRACE_DONE
PILOT_LB_STEPR_L=0.72 PILOT_LB_STEPR_R=0.95 $P/capped.sh 40G $P/out/lingbot_m2/memtrace.txt $P/lingbot_four.sh m2
