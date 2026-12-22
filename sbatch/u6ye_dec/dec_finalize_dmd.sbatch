#!/bin/bash
# Finalise ARM C after the human review.  CPU only.
#   CONJ_RULE=dmd_era (default): conjuration from the DMD-era audit queue
#     ($SCORE_OUT/conjuration_dmd_era/conjuration_v2_adjudication.csv), finalised
#     with the same-era review script -- the procedure of the published DMD rows.
#   CONJ_RULE=step500: use dec_finalize.sbatch instead (80-class audit + full-window
#     triage queues), i.e.  CANDIDATES=ours_mseinit SCORE_TAG=dmd_mseinit sbatch dec_finalize.sbatch
# Also needs $SCORE_OUT/long_relocation_adjudication.csv if abrupt cuts were proposed.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-finalize-dmdmse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -euo pipefail
source "${DEC_ENV_DMD:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env_dmd.sh}"
[ "${CONJ_RULE:-dmd_era}" = dmd_era ] || dec_die "for CONJ_RULE=step500 use dec_finalize.sbatch (see header)"
CANDIDATES=$ARM_C_ID
OUT=${SCORE_OUT:-$DEC_ROOT/scoring/dmd_${ARM_C_TAG}}
case "$OUT" in "$DEC_ROOT"/*) ;; *) dec_die "SCORE_OUT must be under $DEC_ROOT" ;; esac
CONFIG=$OUT/panel32_candidates_eval_config.json
FINAL=$OUT/final_dmd_era
TOOLS=$DEC_PYDIR/score_tools.py
ERA=$OUT/conjuration_dmd_era
REVIEW=$ERA/conjuration_v2_adjudication.csv
EVALUATION_ID=${EVALUATION_ID:-mixed-panel32-dec-dmd-${ARM_C_TAG}-v3}
LABEL=${CANDIDATE_LABEL:-Ours, DMD from the MSE ODE checkpoint}
PUBLISHED_DMD=${PUBLISHED_DMD:-$REF_OLD/panel32_dmd_observations.csv}

test -s "$OUT/logs/PRE_ADJUDICATION.COMPLETE"
test -s "$ERA/DMD_ERA_AUDIT.COMPLETE"
dec_verify_pins "$ENGINE_ROOT" "${ERA_PINS[@]}"
mkdir -p "$FINAL"
dec_scoring_env "$CONFIG" "ours_no_gan,lingbot,dreamx,matrixgame2,minwm,yume5b,$CANDIDATES" "/tmp/arrwm_dec_score_${SLURM_JOB_ID:-$$}"

"$PY" - "$REVIEW" <<'PY'
import sys
import pandas as pd
review = pd.read_csv(sys.argv[1], keep_default_na=False)
verdict = pd.to_numeric(review.adjudication, errors="coerce")
if (~verdict.isin([0, 1])).any() or review.reason.astype(str).str.strip().eq("").any():
    raise SystemExit("DMD-era conjuration review is incomplete (adjudication 0/1 and reason required)")
print({"reviewed_rows": len(review), "accepted": int(verdict.sum())})
PY

# Same-era finaliser, run in place from the scratch tree (hash-pinned).
( cd "$ENGINE_ROOT" && PYTHONPATH="$ENGINE_ROOT/grids/eval:$ENGINE_ROOT/code_release" \
    "$PY" grids/eval/panel32_conjuration_v2_review.py finalize \
      --manifest "$OUT/candidate_video_manifest.csv" --adjudication "$REVIEW" \
      --output "$OUT/conjuration_dmd_era_final" ) >"$OUT/logs/conjuration_dmd_era_finalize.log"
cp "$OUT/conjuration_dmd_era_final/conjuration_v2_windows.csv" "$OUT/conjuration_windows.csv"
echo "conjuration_rule=dmd_era source=$OUT/conjuration_dmd_era_final $(date -Is)" >"$OUT/logs/conjuration_windows_source.txt"

cd "$CODE"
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

"$PY" "$TOOLS" write-aggregate-config --models "$CANDIDATES" --labels "$CANDIDATES=$LABEL" \
  --evaluation-id "$EVALUATION_ID" --output "$OUT/panel32_aggregate_candidates_dmd_era.json"
"$PY" grids/eval/panel32_normalize_metrics.py \
  --out "$OUT" --manifest "$PANEL" --eval-config "$CONFIG" \
  --aggregate-config "$OUT/panel32_aggregate_candidates_dmd_era.json" \
  --output "$FINAL/panel32_candidate_observations.csv" >"$OUT/logs/normalize_candidates_dmd_era.log"
"$PY" grids/eval/panel32_aggregate.py aggregate --manifest "$PANEL" \
  --config "$OUT/panel32_aggregate_candidates_dmd_era.json" \
  --observations "$FINAL/panel32_candidate_observations.csv" \
  --output "$FINAL/panel32_candidates_aggregate" >"$OUT/logs/aggregate_candidates_dmd_era.log"
[ ! -f "$OUT/long_relocation_events_adjudicated.csv" ] || cp "$OUT/long_relocation_events_adjudicated.csv" "$FINAL/"
cp "$OUT/conjuration_dmd_era_final/conjuration_v2_events_adjudicated.csv" "$FINAL/long_conjuration_events_adjudicated.csv"
printf 'completed=%s\nconjuration_rule=dmd_era\n' "$(date -Is)" >"$OUT/logs/EVALUATION_DMD_ERA.COMPLETE"
echo "DEC_FINALIZE_DMD_COMPLETE candidate=$CANDIDATES final=$FINAL $(date -Is)"

# Convenience (non-fatal): aggregate next to the PUBLISHED ours_no_gan rows,
# copied unchanged from the frozen DMD observation table.
if [ -s "$PUBLISHED_DMD" ]; then
  (
    set -e
    "$PY" "$TOOLS" write-aggregate-config --models "$CANDIDATES,ours_no_gan_published" \
      --labels "$CANDIDATES=$LABEL;ours_no_gan_published=Ours (published no-GAN row)" \
      --evaluation-id "$EVALUATION_ID" --output "$OUT/panel32_aggregate_with_no_gan.json"
    "$PY" - "$FINAL/panel32_candidate_observations.csv" "$PUBLISHED_DMD" \
        "$FINAL/panel32_with_no_gan_observations.csv" "$EVALUATION_ID" <<'PY'
import sys
import pandas as pd
cand, published, dest, evaluation_id = sys.argv[1:]
a = pd.read_csv(cand)
b = pd.read_csv(published)
b = b[b.model_id.eq("ours_no_gan")].copy()
assert len(b) == 32 * 9 * 22, len(b)
b["evaluation_id"] = evaluation_id
b["model_id"] = "ours_no_gan_published"
out = pd.concat([a, b], ignore_index=True)
assert not out.duplicated(["context_id", "action", "model_id", "metric", "window_start_s"]).any()
out.to_csv(dest, index=False)
print({"rows": len(out)})
PY
    "$PY" grids/eval/panel32_aggregate.py aggregate --manifest "$PANEL" \
      --config "$OUT/panel32_aggregate_with_no_gan.json" \
      --observations "$FINAL/panel32_with_no_gan_observations.csv" \
      --output "$FINAL/panel32_with_no_gan_aggregate" >"$OUT/logs/aggregate_with_no_gan.log"
    echo "DEC_FINALIZE_DMD_WITH_NO_GAN_COMPLETE"
  ) || echo "DEC_FINALIZE_DMD_WARNING: side-by-side aggregate with the published ours_no_gan rows failed (candidate results above are unaffected)"
fi
