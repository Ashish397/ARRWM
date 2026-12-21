#!/bin/bash
# Step the MSE ODE job's time limit down 5 min at a time until it is not refused on the allocation limit.
# Run length follows the limit so the job always ends cleanly at a checkpoint with inference copies.
cd /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec || exit 1
prev=$1
for L in $(seq 300 -5 155); do
  if   [ $L -ge 300 ]; then N=800; CKE=200; KEEP=2
  elif [ $L -ge 265 ]; then N=700; CKE=100; KEEP=3
  elif [ $L -ge 230 ]; then N=600; CKE=100; KEEP=3
  elif [ $L -ge 190 ]; then N=500; CKE=100; KEEP=3
  else N=400; CKE=100; KEEP=3; fi
  [ -n "$prev" ] && scancel $prev
  T=$(printf "%d:%02d:00" $((L/60)) $((L%60)))
  prev=$(sbatch --parsable --time=$T --job-name=abl-mseode --export=ALL,ABL=mseode,ABL_NOVID=1,ABL_MAXSTEPS=$N,ABL_CKPT_EVERY=$CKE,ABL_KEEP=$KEEP tn_abl_fm_dec18.sbatch) || { echo "sbatch failed at $T"; exit 1; }
  for k in 1 2 3; do sleep 7; SR=$(squeue -h -j $prev -o "%T %r"); case "$SR" in *AssocGrp*|RUNNING*) break;; esac; done
  echo "$(date -u +%H:%M:%S) j$prev limit $T steps $N -> $SR"
  case "$SR" in *AssocGrp*) continue;; *) echo "STOP: not refused on allocation"; squeue -u $USER -h -o "%i %j %T %r %M %l %N"; exit 0;; esac
done
echo "reached the floor (2:35, 400 steps) and still refused; last job $prev left pending"
