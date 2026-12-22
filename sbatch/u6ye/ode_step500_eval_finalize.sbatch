#!/bin/bash
# Finalize human-audited step-500 ODE metrics, aggregate, report, and plot.
# Submit only after filling conjuration_v2_adjudication.csv and, when present,
# long_relocation_adjudication.csv.
#SBATCH --job-name=ode500-eval-finalize
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/ode500-eval-finalize_%j.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/ode500-eval-finalize_%j.err

set -euo pipefail

PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
export PATH="$(dirname "$PY"):$PATH"
CODE=/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM
OUT=${ODE_EVAL_OUT:-/projects/u6ye/u6qf/ode14e_straggler/eval_step500_panel32}
OLD=/projects/u6ye/u6qf/panel32_v3_stage/eval_final
CONFIG=$OUT/panel32_ode_step500_eval_config.json
PANEL=$CODE/grids/eval/panel32_locked_v3.json
FINAL=$OUT/final
REVIEW=$OUT/conjuration_v2_audit/conjuration_v2_adjudication.csv
FULL_WINDOW_REVIEW=$OUT/conjuration_v2_full_window/human_hand_adjudication.csv

test -f "$OUT/logs/PRE_ADJUDICATION_COMPLETE"
mkdir -p "$OUT/logs" "$FINAL/paper_figures"
export ARR="$CODE"
export PANEL32_EVAL_CONFIG="$CONFIG"
export FLEET30S_MODELS=ours_no_gan,lingbot,dreamx,matrixgame2,minwm,yume5b,ours_kl4rung,ours_mse4rung
export PYTHONPATH="$CODE/grids/eval:$CODE/code_release${PYTHONPATH:+:$PYTHONPATH}"
cd "$CODE"

"$PY" grids/eval/panel32_conjuration_v2_review.py finalize \
  --manifest "$OUT/candidate_video_manifest.csv" \
  --adjudication "$REVIEW" \
  --output "$OUT/conjuration_v2_final" \
  >"$OUT/logs/conjuration_v2_finalize.log"
"$PY" grids/eval/panel32_conjuration_v2_full_window_triage.py finalize \
  --manifest "$OUT/candidate_video_manifest.csv" \
  --scores "$OUT/conjuration_v2_full_window/full_window_scores.csv" \
  --adjudication "$FULL_WINDOW_REVIEW" \
  --sidecar "$OUT/conjuration_v2_full_window/merge.json" \
  --output "$OUT/conjuration_v2_full_window_final" \
  >"$OUT/logs/conjuration_v2_full_window_finalize.log"
"$PY" grids/eval/panel32_combine_conjuration_audits.py \
  --manifest "$OUT/candidate_video_manifest.csv" \
  --detector-windows "$OUT/conjuration_v2_final/conjuration_v2_windows.csv" \
  --detector-events "$OUT/conjuration_v2_final/conjuration_v2_events_adjudicated.csv" \
  --detector-summary "$OUT/conjuration_v2_final/conjuration_v2_summary.json" \
  --full-window-windows "$OUT/conjuration_v2_full_window_final/human_hand_windows.csv" \
  --full-window-events "$OUT/conjuration_v2_full_window_final/human_hand_events_adjudicated.csv" \
  --full-window-summary "$OUT/conjuration_v2_full_window_final/summary.json" \
  --output-windows "$OUT/conjuration_v2_final_combined/conjuration_v2_windows.csv" \
  --output-events "$OUT/conjuration_v2_final_combined/conjuration_v2_events_adjudicated.csv" \
  --provenance "$OUT/conjuration_v2_final_combined/provenance.json" \
  >"$OUT/logs/conjuration_v2_combine.log"
cp "$OUT/conjuration_v2_final_combined/conjuration_v2_windows.csv" \
  "$OUT/conjuration_windows.csv"

reloc_args=()
abrupt=$("$PY" - "$OUT/long_relocation/long_relocation_dense.csv" <<'PY'
import pandas as pd
import sys
d = pd.read_csv(sys.argv[1])
print(int(d.abrupt_cut.sum()) if len(d) else 0)
PY
)
if [ "$abrupt" -gt 0 ]; then
  test -s "$OUT/long_relocation_adjudication.csv"
  reloc_args=(--adjudication "$OUT/long_relocation_adjudication.csv")
fi
"$PY" grids/eval/finalize_iclr_long_relocation.py \
  --direct "$OUT/relocation_panel_rows.csv" \
  --chain "$OUT/long_relocation/long_relocation_rows.csv" \
  --events "$OUT/long_relocation/long_relocation_events.csv" \
  --dense "$OUT/long_relocation/long_relocation_dense.csv" \
  "${reloc_args[@]}" --out "$OUT" \
  >"$OUT/logs/long_relocation_finalize.log"

"$PY" grids/eval/panel32_normalize_metrics.py \
  --out "$OUT" --manifest "$PANEL" --eval-config "$CONFIG" \
  --aggregate-config "$CODE/grids/eval/panel32_aggregate_ode_step500_candidates.json" \
  --output "$OUT/panel32_ode_step500_candidate_observations.csv" \
  >"$OUT/logs/normalize_ode_step500_candidates.log"

"$PY" - "$OUT" "$OLD" "$FINAL" <<'PY'
import os
import sys
from pathlib import Path
import pandas as pd

out, old, final = map(Path, sys.argv[1:])
evaluation_id = "mixed-panel32-ode-step500-v3"

candidates = pd.read_csv(out / "panel32_ode_step500_candidate_observations.csv")
prior = pd.read_csv(old / "panel32_ode_observations.csv")
minwm = prior[prior.model_id.eq("minwm_ode")].copy()
minwm["evaluation_id"] = evaluation_id
assert len(candidates) == 2 * 32 * 9 * 22
assert len(minwm) == 32 * 9 * 22
observations = pd.concat([candidates, minwm], ignore_index=True)
assert len(observations) == 3 * 32 * 9 * 22
assert not observations.duplicated(
    ["context_id", "action", "model_id", "metric", "window_start_s"]
).any()
final.mkdir(parents=True, exist_ok=True)
observations.to_csv(final / "panel32_ode_observations.csv", index=False)

for name in ("panel32_main_observations.csv", "panel32_dmd_observations.csv"):
    (final / name).write_bytes((old / name).read_bytes())

def combine_events(old_path, new_path, destination, flag):
    old_frame = pd.read_csv(old_path)
    new_frame = pd.read_csv(new_path)
    old_frame = old_frame[~old_frame.model.isin(["ours_kl4rung", "ours_mse4rung"])]
    combined = pd.concat([old_frame, new_frame], ignore_index=True, sort=False)
    key = ["scene", "model", "time_s"]
    assert not combined.duplicated(key).any()
    values = pd.to_numeric(combined[flag], errors="coerce")
    assert values.notna().all() and values.isin([0, 1]).all()
    combined.to_csv(destination, index=False)

combine_events(
    old / "long_relocation_events_adjudicated.csv",
    out / "long_relocation_events_adjudicated.csv",
    final / "long_relocation_events_adjudicated.csv",
    "relocation_flag",
)
old_conj = old / "conjuration_v2_final/conjuration_v2_events_adjudicated.csv"
combine_events(
    old_conj,
    out / "conjuration_v2_final_combined/conjuration_v2_events_adjudicated.csv",
    final / "long_conjuration_events_adjudicated.csv",
    "conjuration_flag",
)
print({"ode_observations": len(observations)})
PY

"$PY" grids/eval/panel32_aggregate.py aggregate \
  --manifest "$PANEL" \
  --config "$CODE/grids/eval/panel32_aggregate_ode_step500.json" \
  --observations "$FINAL/panel32_ode_observations.csv" \
  --output "$FINAL/panel32_ode_aggregate" \
  >"$OUT/logs/aggregate_ode_step500.log"

"$PY" grids/eval/panel32_paper_report.py \
  --manifest "$PANEL" \
  --main-config "$CODE/grids/eval/panel32_aggregate_main.json" \
  --main-observations "$FINAL/panel32_main_observations.csv" \
  --ode-config "$CODE/grids/eval/panel32_aggregate_ode_step500.json" \
  --ode-observations "$FINAL/panel32_ode_observations.csv" \
  --dmd-config "$CODE/grids/eval/panel32_aggregate_dmd.json" \
  --dmd-observations "$FINAL/panel32_dmd_observations.csv" \
  --long-relocation-adjudication "$FINAL/long_relocation_events_adjudicated.csv" \
  --long-conjuration-adjudication "$FINAL/long_conjuration_events_adjudicated.csv" \
  --output-json "$FINAL/panel32_final_report.json" \
  --output-markdown "$FINAL/panel32_final_report.md" \
  >"$OUT/logs/paper_report.log"

"$PY" grids/eval/panel32_render_six_axis_overall.py \
  --final-dir "$FINAL" --paper-figures "$FINAL/paper_figures" \
  --long-relocation-adjudication "$FINAL/long_relocation_events_adjudicated.csv" \
  --long-conjuration-adjudication "$FINAL/long_conjuration_events_adjudicated.csv" \
  >"$OUT/logs/overall_figures.log"

touch "$OUT/logs/EVALUATION_COMPLETE"
echo "ODE500_EVALUATION_COMPLETE $(date -Is)"
