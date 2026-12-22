#!/bin/bash
# Submit the final aggregation/figure job only after every human-review field
# has an explicit valid value. Safe to call repeatedly.
set -euo pipefail

: "${ODE_ROOT:=/projects/u6ye/u6qf/ode14e_straggler}"
: "${ODE_CODE:=${ODE_ROOT}/runtime/ARRWM}"
: "${ODE_EVAL_OUT:=${ODE_ROOT}/eval_step500_panel32}"
: "${ODE_PY:=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python}"

OUT=$ODE_EVAL_OUT
STATE=$OUT/finalize_job.env
REGULAR=$OUT/conjuration_v2_audit/conjuration_v2_adjudication.csv
FULL=$OUT/conjuration_v2_full_window/human_hand_adjudication.csv

test -f "$OUT/logs/PRE_ADJUDICATION_COMPLETE"
if [ -f "$OUT/logs/EVALUATION_COMPLETE" ]; then
  echo "ODE500_EVALUATION_ALREADY_COMPLETE output=$OUT/final"
  exit 0
fi

# This is deliberately only a completeness gate. The finalizer performs the
# stronger digest, schema, manifest, birth-time and event-table validations.
"$ODE_PY" - "$REGULAR" "$FULL" <<'PY'
import sys
from pathlib import Path
import pandas as pd

regular_path, full_path = map(Path, sys.argv[1:])
for path in (regular_path, full_path):
    if not path.is_file():
        raise SystemExit(f"missing adjudication table: {path}")

regular = pd.read_csv(regular_path, keep_default_na=False)
needed = {"adjudication", "reason"}
if not needed.issubset(regular.columns):
    raise SystemExit(f"regular adjudication lacks {sorted(needed - set(regular.columns))}")
verdict = pd.to_numeric(regular.adjudication, errors="coerce")
if ((~verdict.isin([0, 1])).any() or
        regular.reason.astype(str).str.strip().eq("").any()):
    raise SystemExit("regular conjuration review is incomplete")

full = pd.read_csv(full_path, keep_default_na=False)
needed = {"adjudication", "human_or_hand_involved", "birth_time_s", "reason"}
if not needed.issubset(full.columns):
    raise SystemExit(f"full-window adjudication lacks {sorted(needed - set(full.columns))}")
verdict = pd.to_numeric(full.adjudication, errors="coerce")
involvement = pd.to_numeric(full.human_or_hand_involved, errors="coerce")
birth = pd.to_numeric(full.birth_time_s, errors="coerce")
if ((~verdict.isin([0, 1])).any() or (~involvement.isin([0, 1])).any() or
        full.reason.astype(str).str.strip().eq("").any() or
        (verdict.eq(1) & birth.isna()).any() or
        (verdict.eq(0) & birth.notna()).any()):
    raise SystemExit("full-window human/hand review is incomplete")
print({"regular_review_rows": len(regular), "full_window_review_rows": len(full)})
PY

abrupt=$("$ODE_PY" - "$OUT/long_relocation/long_relocation_dense.csv" <<'PY'
import pandas as pd
import sys
d = pd.read_csv(sys.argv[1])
print(int(pd.to_numeric(d.abrupt_cut, errors="raise").eq(1).sum()))
PY
)
if [ "$abrupt" -gt 0 ]; then
  test -s "$OUT/long_relocation_adjudication.csv"
fi

job=
if [ -s "$STATE" ]; then
  # shellcheck source=/dev/null
  source "$STATE"
  job=${FINALIZE_JOB:-}
fi
if [ -n "$job" ] && squeue -h -j "$job" -o '%a|%T|%r' 2>/dev/null | \
    grep -Eq '^brics\.u6ye\|(PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED)'; then
  echo "ODE500_FINALIZE_LIVE job=$job"
  exit 0
fi

job=$(sbatch --parsable "$ODE_CODE/sbatch/u6ye/ode_step500_eval_finalize.sbatch")
job=${job%%;*}
temporary="${STATE}.tmp.$$"
printf 'FINALIZE_JOB=%q\n' "$job" >"$temporary"
mv "$temporary" "$STATE"
echo "ODE500_FINALIZE_SUBMITTED job=$job"
