#!/bin/bash
# Merge the independent step-500 metric producers and prepare audit queues.
#SBATCH --job-name=ode500-eval-phase1
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/ode500-eval-phase1_%j.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/ode500-eval-phase1_%j.err

set -euo pipefail

PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
export PATH="$(dirname "$PY"):$PATH"
CODE=/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM
OUT=${ODE_EVAL_OUT:-/projects/u6ye/u6qf/ode14e_straggler/eval_step500_panel32}
OLD=/projects/u6ye/u6qf/panel32_v3_stage/eval_final
CONFIG=$OUT/panel32_ode_step500_eval_config.json
ALL_MODELS=ours_no_gan,lingbot,dreamx,matrixgame2,minwm,yume5b,ours_kl4rung,ours_mse4rung

test -f "$OUT/logs/SETUP_COMPLETE"
for task in cpu style control longreloc; do
  for shard in $(seq 0 31); do test -f "$OUT/markers/${task}_shard${shard}.COMPLETE"; done
done
for task in geometry conjuration-audit; do
  for shard in $(seq 0 63); do test -f "$OUT/markers/${task}_shard${shard}.COMPLETE"; done
done

export ARR="$CODE"
export PANEL32_EVAL_CONFIG="$CONFIG"
export FLEET30S_MODELS="$ALL_MODELS"
export PYTHONPATH="$CODE/grids/eval:$CODE/code_release${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=32 MKL_NUM_THREADS=32
cd "$CODE"

# Combine fresh candidate CPU measurements with the frozen transferred family
# seats.  The candidate rows replace the old ODE rows by construction.
"$PY" - "$OUT" "$OLD" <<'PY'
import os
import sys
from pathlib import Path
import pandas as pd

out, old = map(Path, sys.argv[1:])
refs = {"ours_no_gan", "lingbot", "dreamx", "matrixgame2", "minwm", "yume5b"}
candidates = {"ours_kl4rung", "ours_mse4rung"}
raw = out / "raw_shards" / "cpu"
raw.mkdir(parents=True, exist_ok=True)
for stem, per_video in (("cpu_endpoints", 3), ("cpu_windows", 6)):
    paths = sorted(out.glob(f"{stem}_shard*.csv"))
    assert len(paths) == 32, (stem, len(paths))
    fresh = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    frozen = pd.read_csv(old / f"{stem}.csv")
    frozen = frozen[frozen.model.isin(refs)].copy()
    assert set(fresh.model) == candidates
    assert len(fresh) == len(candidates) * 32 * 9 * per_video
    assert len(frozen) == len(refs) * 32 * 9 * per_video
    key = ["scene", "model", "horizon_s" if stem == "cpu_endpoints" else "window_start_s"]
    combined = pd.concat([frozen, fresh], ignore_index=True, sort=False)
    assert not combined.duplicated(key).any()
    assert len(combined) == (len(refs) + len(candidates)) * 32 * 9 * per_video
    target = out / f"{stem}.csv"
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    combined.to_csv(temporary, index=False)
    temporary.replace(target)
    for path in paths:
        path.replace(raw / path.name)
print({"cpu_models": 8, "cpu_videos": 8 * 32 * 9})
PY

"$PY" grids/eval/final_v2_summarize.py --out "$OUT" \
  >"$OUT/logs/cpu_summary.log"

# Merge GPU producers, then replace the historical ORB/cardinal control rule
# with the final independent 45-degree / magnitude-vector rule.
"$PY" - "$OUT" <<'PY'
import sys
from pathlib import Path
import final_v3_quality_summary as quality

out = Path(sys.argv[1])
style = quality.shards(out, "style_windows")
control = quality.shards(out, "control_windows")
geometry = quality.json_windows(out, "geometry")
assert len(style) == 2 * 32 * 9 * 6
assert len(control) == 2 * 32 * 9 * 6
assert len(geometry) == 2 * 32 * 9 * 6
print({"style_rows": len(style), "control_rows": len(control),
       "geometry_rows": len(geometry)})
PY
"$PY" grids/eval/panel32_score_vector_control.py \
  --raw-control "$OUT/control_windows.csv" \
  --output "$OUT/control_window_scored.csv" \
  >"$OUT/logs/vector_control.log"

# Merge temporal relocation scans and apply the native-frame abrupt-cut gate.
"$PY" grids/eval/iclr_long_relocation.py --out "$OUT/long_relocation" \
  --merge --expected-scenes 288 --expected-models 2 \
  >"$OUT/logs/long_relocation_merge.log"
"$PY" grids/eval/iclr_dense_relocation_gate.py \
  --events "$OUT/long_relocation/long_relocation_events.csv" \
  --manifest "$OUT/candidate_video_manifest.csv" \
  --out "$OUT/long_relocation/long_relocation_dense.csv" \
  --workers 32 --boundary-only \
  >"$OUT/logs/long_relocation_dense.log"

# Validate and merge the high-recall RT-DETR temporal audit queue.  Labels
# remain explicitly unadjudicated until the evidence sheets are inspected.
"$PY" - "$OUT/conjuration_v2_audit" <<'PY'
import json
import os
import sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1])
frames = []
processed = 0
for shard in range(64):
    tag = f"shard{shard:03d}-of-064"
    summary = json.loads((root / f"summary_{tag}.json").read_text())
    assert summary["status"] == "pass" and not summary["errors"]
    processed += int(summary["processed_videos"])
    frames.append(pd.read_csv(root / f"candidates_{tag}.csv"))
assert processed == 2 * 32 * 9, processed
rows = pd.concat(frames, ignore_index=True)
if len(rows):
    assert not rows.duplicated(["scene", "model", "window_start_s", "candidate_index"]).any()
target = root / "all_candidates.csv"
temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
rows.to_csv(temporary, index=False)
temporary.replace(target)
print({"processed_videos": processed, "candidates": len(rows)})
PY

printf 'completed=%s\n' "$(date -Is)" >"$OUT/logs/PHASE1_COMPLETE"
echo "ODE500_EVAL_PHASE1_COMPLETE $(date -Is)"
