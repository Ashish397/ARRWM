#!/bin/bash
T=/home/ashish/ARRWM_data/panel64_candidates_dec19/timing
for L in 30 60; do TAG=_off1 LB_OFFLOAD_SET=1 bash $T/time_ext.sh lingbot $L sekai-walk-02 F 1; done
for L in 30 60; do TAG=_cpufr MW_RUNNER=$T/minwm_runner_cpuframes.py bash $T/time_ext.sh minwm $L sekai-walk-02 F 1; done
for L in 30 60; do bash $T/time_yume.sh $L 1; done
echo QUEUE2 DONE
