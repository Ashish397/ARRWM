#!/bin/bash
# Publish direct-relocation rows and prepare any remaining human audit sheets.
#SBATCH --job-name=ode500-pre-adjudication
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/ode500-pre-adjudication_%j.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/ode500-pre-adjudication_%j.err

set -euo pipefail

PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
export PATH="$(dirname "$PY"):$PATH"
CODE=/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM
OUT=${ODE_EVAL_OUT:-/projects/u6ye/u6qf/ode14e_straggler/eval_step500_panel32}
CONFIG=$OUT/panel32_ode_step500_eval_config.json

export ARR="$CODE"
export PANEL32_EVAL_CONFIG="$CONFIG"
export FLEET30S_MODELS=ours_no_gan,lingbot,dreamx,matrixgame2,minwm,yume5b,ours_kl4rung,ours_mse4rung
export PYTHONPATH="$CODE/grids/eval:$CODE/code_release${PYTHONPATH:+:$PYTHONPATH}"
cd "$CODE"

"$PY" grids/eval/panel32_direct_relocation_shard.py \
  --out "$OUT" --shard-count 32 --merge \
  >"$OUT/logs/direct_relocation_merge.log"

abrupt=$("$PY" - "$OUT/long_relocation/long_relocation_dense.csv" <<'PY'
import pandas as pd
import sys
d = pd.read_csv(sys.argv[1])
print(int(d.abrupt_cut.sum()) if len(d) else 0)
PY
)
if [ "$abrupt" -gt 0 ]; then
  mkdir -p "$OUT/long_relocation/audit/candidates"
  "$PY" grids/eval/render_iclr_relocation_candidates.py \
    --events "$OUT/long_relocation/long_relocation_dense.csv" \
    --manifest "$OUT/candidate_video_manifest.csv" \
    --out "$OUT/long_relocation/audit/candidates" --abrupt-only \
    >"$OUT/logs/long_relocation_candidates.log"
fi

candidate_count=$("$PY" - "$OUT/conjuration_v2_audit/all_candidates.csv" <<'PY'
import pandas as pd
import sys
try:
    d = pd.read_csv(sys.argv[1])
except pd.errors.EmptyDataError:
    d = pd.DataFrame()
print(len(d))
PY
)
"$PY" grids/eval/panel32_conjuration_v2_review.py merge \
  --manifest "$OUT/candidate_video_manifest.csv" \
  --candidates "$OUT/conjuration_v2_audit" \
  --output "$OUT/conjuration_v2_audit/conjuration_v2_adjudication.csv" \
  >"$OUT/logs/conjuration_v2_review_merge.log"
"$PY" grids/eval/panel32_conjuration_v2_review.py render \
  --manifest "$OUT/candidate_video_manifest.csv" \
  --candidates "$OUT/conjuration_v2_audit/conjuration_v2_adjudication.csv" \
  --output "$OUT/conjuration_v2_audit/review" \
  >"$OUT/logs/conjuration_v2_review_render.log"
"$PY" grids/eval/panel32_conjuration_v2_full_window_triage.py merge \
  --manifest "$OUT/candidate_video_manifest.csv" \
  --shards "$OUT/conjuration_v2_full_window/score_shards" \
  --output "$OUT/conjuration_v2_full_window" \
  >"$OUT/logs/conjuration_v2_full_window_merge.log"
full_window_count=$("$PY" - "$OUT/conjuration_v2_full_window/human_hand_adjudication.csv" <<'PY'
import pandas as pd
import sys
print(len(pd.read_csv(sys.argv[1])))
PY
)
printf 'abrupt_long_relocation_candidates=%s\nconjuration_candidates=%s\nfull_window_human_hand_candidates=%s\n' \
  "$abrupt" "$candidate_count" "$full_window_count" >"$OUT/logs/adjudication_required.txt"
printf 'completed=%s\n' "$(date -Is)" >"$OUT/logs/PRE_ADJUDICATION_COMPLETE"
echo "ODE500_PRE_ADJUDICATION_COMPLETE abrupt=$abrupt conjuration=$candidate_count human_hand=$full_window_count $(date -Is)"
