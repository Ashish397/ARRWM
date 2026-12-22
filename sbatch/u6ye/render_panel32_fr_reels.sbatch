#!/bin/bash
# Render the 64 locked-panel forward/right comparison filmstrips on u6ye.
#SBATCH --job-name=panel32-fr-reels
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/panel32-fr-reels_%j.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/panel32-fr-reels_%j.err

set -euo pipefail

PYTHON=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
CODE=/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM
STAGE=/projects/u6ye/u6qf/panel32_v3_stage
OUTPUT=$STAGE/eval_step500/figures/reels_fr_all32

mkdir -p "$OUTPUT"
"$PYTHON" "$CODE/grids/eval/render_iclr_rollout_samples.py" \
  --manifest "$STAGE/eval_step500/video_manifest_references.csv" \
  --eval-config "$STAGE/eval_step500/panel32_reference_eval_config.json" \
  --figures "$OUTPUT" \
  --workers 16

count=$(find "$OUTPUT" -maxdepth 1 -type f -name 'rollout_comparison_*_15s.png' | wc -l)
test "$count" -eq 64
echo "PANEL32_FR_REELS_COMPLETE count=$count output=$OUTPUT"
