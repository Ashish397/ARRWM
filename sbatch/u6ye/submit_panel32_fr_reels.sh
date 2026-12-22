#!/bin/bash
# Idempotently ensure the 64 forward/right comparison reels are rendered.
set -euo pipefail
ROOT=/projects/u6ye/u6qf/ode14e_straggler
CODE=$ROOT/runtime/ARRWM
OUT=/projects/u6ye/u6qf/panel32_v3_stage/eval_step500/figures/reels_fr_all32
STATE=$ROOT/eval_step500_panel32/reel_job.env
mkdir -p "$OUT" "$(dirname "$STATE")"

count=$(find "$OUT" -maxdepth 1 -type f -name 'rollout_comparison_*_15s.png' | wc -l)
if [ "$count" -eq 64 ]; then
  echo "PANEL32_FR_REELS_ALREADY_COMPLETE count=64 output=$OUT"
  exit 0
fi

job=${REEL_JOB_ID:-6853354}
if [ -s "$STATE" ]; then
  # shellcheck source=/dev/null
  source "$STATE"
  job=${PANEL32_FR_REEL_JOB:-$job}
fi
if ! squeue -h -j "$job" -o '%a|%T' 2>/dev/null | \
    grep -Eq '^brics\.u6ye\|(PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED)$'; then
  job=$(sbatch --parsable "$CODE/sbatch/u6ye/render_panel32_fr_reels.sbatch")
  job=${job%%;*}
  temp="${STATE}.tmp.$$"
  printf 'PANEL32_FR_REEL_JOB=%q\n' "$job" >"$temp"
  mv "$temp" "$STATE"
fi
echo "PANEL32_FR_REELS_PENDING count=$count job=$job output=$OUT"
