#!/bin/bash
# Push only completed human-review CSVs back to u6ye, then invoke the guarded
# finalizer. This is intentionally manual and is never called by the watcher.
set -euo pipefail

LOCAL_ROOT=${LOCAL_ROOT:-/home/ashish/ARRWM}
REMOTE_HOST=${REMOTE_HOST:-u6ye.aip2.isambard}
REMOTE_CODE=${REMOTE_CODE:-/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM}
REMOTE_EVAL=${REMOTE_EVAL:-/projects/u6ye/u6qf/ode14e_straggler/eval_step500_panel32}
INBOX=${LOCAL_EVAL_INBOX:-$LOCAL_ROOT/analysis/ode_step500_u6ye}

regular=$INBOX/conjuration_v2_audit/conjuration_v2_adjudication.csv
full=$INBOX/conjuration_v2_full_window/human_hand_adjudication.csv
test -s "$regular"
test -s "$full"

rsync -az "$regular" \
  "$REMOTE_HOST:$REMOTE_EVAL/conjuration_v2_audit/conjuration_v2_adjudication.csv"
rsync -az "$full" \
  "$REMOTE_HOST:$REMOTE_EVAL/conjuration_v2_full_window/human_hand_adjudication.csv"

local_relocation=$INBOX/long_relocation_adjudication.csv
if [ -s "$local_relocation" ]; then
  rsync -az "$local_relocation" \
    "$REMOTE_HOST:$REMOTE_EVAL/long_relocation_adjudication.csv"
fi

ssh "$REMOTE_HOST" \
  "bash '$REMOTE_CODE/sbatch/u6ye/submit_ode_step500_finalize.sh'"
