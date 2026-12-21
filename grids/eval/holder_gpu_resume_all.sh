#!/bin/bash
# All 2,304 DMD videos already have complete GPU scores. The dependent
# 12-hour holder runs the staged workstation fleet on all four GPUs.
set -u
R=/lus/lfs1aip2/scratch/u6qf/as1748.u6qf/ARRWM_straggler
bash "$R/ARRWM/grids/eval/holder_local_gpu.sh"
local_status=$?
echo "resume_all local=$local_status $(date)"
test "$local_status" -eq 0
