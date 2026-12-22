#!/bin/bash
# Finalise candidate metrics AFTER the human review tables are filled in:
#   $SCORE_OUT/conjuration_v2_audit/conjuration_v2_adjudication.csv
#   $SCORE_OUT/conjuration_v2_full_window/human_hand_adjudication.csv
#   $SCORE_OUT/long_relocation_adjudication.csv        (only if abrupt cuts > 0)
# Mirrors sbatch/u6ye/ode_step500_eval_finalize.sbatch through normalisation and
# aggregation for an arbitrary candidate list (the paper report / figure steps
# of that script are specific to the published tables and are not repeated).
# CPU only.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-finalize
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -euo pipefail
source "${DEC_ENV:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env.sh}"
CANDIDATES=${CANDIDATES:-$ARM_A_ID,$ARM_B_ID}
SCORE_TAG=${SCORE_TAG:-teacher}
OUT=${SCORE_OUT:-$DEC_ROOT/scoring/$SCORE_TAG}
case "$OUT" in "$DEC_ROOT"/*) ;; *) dec_die "SCORE_OUT must be under $DEC_ROOT" ;; esac
CONFIG=$OUT/panel32_candidates_eval_config.json
FINAL=$OUT/final
TOOLS=$DEC_PYDIR/score_tools.py
REVIEW=$OUT/conjuration_v2_audit/conjuration_v2_adjudication.csv
FULL_WINDOW_REVIEW=$OUT/conjuration_v2_full_window/human_hand_adjudication.csv
PUBLISHED_ODE=${PUBLISHED_ODE:-$RT_ROOT/eval_step500_panel32/final/panel32_ode_observations.csv}
EVALUATION_ID=${EVALUATION_ID:-mixed-panel32-dec-$SCORE_TAG-v3}
LABELS=${CANDIDATE_LABELS:-teacher_4step=Teacher weights, 4-step student sampler (ODE step 0);teacher_20step=Teacher, 20-step Euler}

test -f "$OUT/logs/PRE_ADJUDICATION.COMPLETE"
mkdir -p "$FINAL"
dec_scoring_env "$CONFIG" "ours_no_gan,lingbot,dreamx,matrixgame2,minwm,yume5b,$CANDIDATES" "/tmp/arrwm_dec_score_${SLURM_JOB_ID:-$$}"
cd "$CODE"

# Completeness gate (same rule as sbatch/u6ye/submit_ode_step500_finalize.sh).
"$PY" - "$REVIEW" "$FULL_WINDOW_REVIEW" <<'PY'
import sys
from pathlib import Path
import pandas as pd

regular_path, full_path = map(Path, sys.argv[1:])
for path in (regular_path, full_path):
    if not path.is_file():
        raise SystemExit(f"missing adjudication table: {path}")
regular = pd.read_csv(regular_path, keep_default_na=False)
verdict = pd.to_numeric(regular.adjudication, errors="coerce")
if (~verdict.isin([0, 1])).any() or regular.reason.astype(str).str.strip().eq("").any():
    raise SystemExit("regular conjuration review is incomplete")
full = pd.read_csv(full_path, keep_default_na=False)
verdict = pd.to_numeric(full.adjudication, errors="coerce")
involvement = pd.to_numeric(full.human_or_hand_involved, errors="coerce")
birth = pd.to_numeric(full.birth_time_s, errors="coerce")
if ((~verdict.isin([0, 1])).any() or (~involvement.isin([0, 1])).any() or
        full.reason.astype(str).str.strip().eq("").any() or
        (verdict.eq(1) & birth.isna()).any() or (verdict.eq(0) & birth.notna()).any()):
    raise SystemExit("full-window human/hand review is incomplete")
print({"regular_review_rows": len(regular), "full_window_review_rows": len(full)})
PY

"$PY" grids/eval/panel32_conjuration_v2_review.py finalize \
  --manifest "$OUT/candidate_video_manifest.csv" --adjudication "$REVIEW" \
  --output "$OUT/conjuration_v2_final" >"$OUT/logs/conjuration_v2_finalize.log"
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
cp "$OUT/conjuration_v2_final_combined/conjuration_v2_windows.csv" "$OUT/conjuration_windows.csv"

reloc_args=()
abrupt=$("$PY" "$TOOLS" count-abrupt --dense "$OUT/long_relocation/long_relocation_dense.csv")
if [ "$abrupt" -gt 0 ]; then
  test -s "$OUT/long_relocation_adjudication.csv"
  reloc_args=(--adjudication "$OUT/long_relocation_adjudication.csv")
fi
"$PY" grids/eval/finalize_iclr_long_relocation.py \
  --direct "$OUT/relocation_panel_rows.csv" \
  --chain "$OUT/long_relocation/long_relocation_rows.csv" \
  --events "$OUT/long_relocation/long_relocation_events.csv" \
  --dense "$OUT/long_relocation/long_relocation_dense.csv" \
  "${reloc_args[@]}" --out "$OUT" >"$OUT/logs/long_relocation_finalize.log"

"$PY" "$TOOLS" write-aggregate-config --models "$CANDIDATES" --labels "$LABELS" \
  --evaluation-id "$EVALUATION_ID" --output "$OUT/panel32_aggregate_candidates.json"
"$PY" grids/eval/panel32_normalize_metrics.py \
  --out "$OUT" --manifest "$PANEL" --eval-config "$CONFIG" \
  --aggregate-config "$OUT/panel32_aggregate_candidates.json" \
  --output "$OUT/panel32_candidate_observations.csv" \
  >"$OUT/logs/normalize_candidates.log"
"$PY" grids/eval/panel32_aggregate.py aggregate --manifest "$PANEL" \
  --config "$OUT/panel32_aggregate_candidates.json" \
  --observations "$OUT/panel32_candidate_observations.csv" \
  --output "$FINAL/panel32_candidates_aggregate" >"$OUT/logs/aggregate_candidates.log"
cp "$OUT/panel32_candidate_observations.csv" "$FINAL/"
for name in long_relocation_events_adjudicated.csv; do
  [ -f "$OUT/$name" ] && cp "$OUT/$name" "$FINAL/"
done
cp "$OUT/conjuration_v2_final_combined/conjuration_v2_events_adjudicated.csv" \
  "$FINAL/long_conjuration_events_adjudicated.csv"
printf 'completed=%s\n' "$(date -Is)" >"$OUT/logs/EVALUATION.COMPLETE"
echo "DEC_FINALIZE_COMPLETE candidates=$CANDIDATES final=$FINAL $(date -Is)"

# Convenience (non-fatal): the same aggregate with the PUBLISHED step-500 KL/MSE
# rows alongside, copied unchanged from the frozen observation table.
if [ -s "$PUBLISHED_ODE" ]; then
  (
    set -e
    "$PY" "$TOOLS" write-aggregate-config --models "$CANDIDATES,ours_kl4rung,ours_mse4rung" \
      --labels "$LABELS;ours_kl4rung=Ours, local KL (ODE step 500, published);ours_mse4rung=Ours, pointwise MSE (ODE step 500, published)" \
      --evaluation-id "$EVALUATION_ID" --output "$OUT/panel32_aggregate_with_step500.json"
    "$PY" - "$OUT/panel32_candidate_observations.csv" "$PUBLISHED_ODE" \
        "$FINAL/panel32_with_step500_observations.csv" "$EVALUATION_ID" <<'PY'
import sys
import pandas as pd
cand, published, dest, evaluation_id = sys.argv[1:]
a = pd.read_csv(cand)
b = pd.read_csv(published)
b = b[b.model_id.isin(["ours_kl4rung", "ours_mse4rung"])].copy()
assert len(b) == 2 * 32 * 9 * 22, len(b)
b["evaluation_id"] = evaluation_id
out = pd.concat([a, b], ignore_index=True)
assert not out.duplicated(["context_id", "action", "model_id", "metric", "window_start_s"]).any()
out.to_csv(dest, index=False)
print({"rows": len(out)})
PY
    "$PY" grids/eval/panel32_aggregate.py aggregate --manifest "$PANEL" \
      --config "$OUT/panel32_aggregate_with_step500.json" \
      --observations "$FINAL/panel32_with_step500_observations.csv" \
      --output "$FINAL/panel32_with_step500_aggregate" >"$OUT/logs/aggregate_with_step500.log"
    echo "DEC_FINALIZE_WITH_STEP500_COMPLETE"
  ) || echo "DEC_FINALIZE_WARNING: side-by-side aggregate with published step-500 rows failed (candidate results above are unaffected)"
fi
