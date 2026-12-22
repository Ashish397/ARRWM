#!/bin/bash
T=/home/ashish/ARRWM_data/panel64_candidates_dec19/timing
bash $T/time_ext.sh matrixgame2 60 sekai-walk-02 F 1
for m in lingbot dreamx minwm; do for L in 30 60; do bash $T/time_ext.sh $m $L sekai-walk-02 F 1; done; done
echo QUEUE1 DONE
