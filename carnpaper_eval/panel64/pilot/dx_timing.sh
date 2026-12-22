#!/bin/bash
# DreamX instrumented 60-s timing run on one seed (after the given pid exits), then its turn readout as a check that output is unchanged.
P=/home/ashish/ARRWM_data/panel64_candidates_dec19/pilot
while [ -n "$WAIT_PID" ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 5; done
PYTHONUNBUFFERED=1 bash $P/run_pilot.sh dreamx timing2 sekai-walk-02
tr '\r' '\n' < $P/out/dreamx_timing2/log_sekai-walk-02.txt | grep -E "pilot-timing|\[pilot\]|100%|Error|Killed" | tail -8 | cut -c1-220
ls -la $P/out/dreamx_timing2/*.mp4 2>/dev/null | cut -c25-200
echo DREAMX_TIMING_DONE
