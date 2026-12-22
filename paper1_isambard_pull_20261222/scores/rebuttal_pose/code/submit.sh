#!/bin/bash
# submit.sh NAME TIME LIST "ESTS" DEADLINE_MIN  -- refuses if our (lb-/mg3-/rb-) job count would exceed 2
n=$(squeue --me -h -o "%j" | grep -cE "^(lb-|mg3-|rb-)")
if [ "$n" -ge 2 ]; then echo "REFUSED: $n of our jobs in queue"; squeue --me -o "%.10i %.20j %.8T %.10M"; exit 1; fi
sbatch --job-name=$1 --time=$2 /projects/u6ye/as1748.u6ye/rebuttal/rebuttal_pose/code/pose.sbatch "$3" "$4" $5
