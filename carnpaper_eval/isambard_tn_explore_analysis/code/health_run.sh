#!/bin/bash
# resolve wandb dirs from the arm logs and run carn_health.py (login-node safe: reads small offline wandb files only)
source /scratch/u6ye/as1748.u6ye/ARRWM/sbatch/dec/tn_explore_env.sh >/dev/null 2>&1
L=$TN_CAMP/logs; args=()
for j in CG1A31:9177808 CG1A32:9177810 CG1B:9177812; do
  a=${j%%:*}; id=${j##*:}; f=$L/${a}_rolling_branch_j$id.log
  [ -s "$f" ] || { echo "== $a j$id: not started"; continue; }
  wd=$(dmd_wandb_dir_from_log "$f"); [ -n "$wd" ] && args+=("$a=$wd") || echo "== $a j$id: no wandb dir yet"
done
ref=$(dmd_wandb_dir_from_log $L/G3_rolling_branch_j9138552.log)
for j in CG1A31:9177808 CG1A32:9177810 CG1B:9177812; do
  a=${j%%:*}; id=${j##*:}; f=$L/${a}_rolling_branch_j$id.log
  [ -s "$f" ] && echo "$a cutoff: $(grep -a -c 'CARN-GAP-MIN\|CARN-GAP\] ride' $f) summaries; last: $(grep -a 'CARN-GAP-MIN\|CARN-GAP\] ride' $f | tail -1 | cut -c1-160)"
  if [ -s "$f" ]; then
    nf=$(grep -a -c "attempt [0-9]* failed" $f); echo "$a launcher attempts failed so far: $nf ($(grep -a "attempt [0-9]* failed" $f | tail -1 | cut -c1-120))"
    [ "$nf" -ge 2 ] && echo "ALERT $a: $nf launcher attempts failed"
    st=$(squeue -j $id -h -o %T); [ -z "$st" ] && echo "NOTE $a j$id no longer in queue: $(tail -1 $TN_CAMP/../tn_explore/slurm/tn-roll_$id.out 2>/dev/null | cut -c1-160)"
  fi
done
[ ${#args[@]} -gt 0 ] && $DMD_PY /projects/u6ye/as1748.u6ye/iclr_dec/tn_explore/analysis/code/carn_health.py "$DEC03_CAMP/extract_wandb_history.py" "${args[@]}" ${ref:+--ref G3=$ref}
