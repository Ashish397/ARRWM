#!/bin/bash
# Validate the two step-500 ODE fleets and build their portable Panel32 manifest.
#SBATCH --job-name=ode500-eval-setup
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/ode500-eval-setup_%j.out
#SBATCH --error=/projects/u6ye/u6qf/ode14e_straggler/runtime/slurm/ode500-eval-setup_%j.err

set -euo pipefail

PY=/projects/public/u6qf/u6qf_xfer/miniforge3/envs/arrwm/bin/python
export PATH="$(dirname "$PY"):$PATH"
CODE=/projects/u6ye/u6qf/ode14e_straggler/runtime/ARRWM
RUNTIME=/projects/u6ye/u6qf/ode14e_straggler/runtime
STAGE=/projects/u6ye/u6qf/panel32_v3_stage
FLEET=/projects/u6ye/u6qf/definitive_final_eval_videos
OUT=/projects/u6ye/u6qf/ode14e_straggler/eval_step500_panel32
CONFIG=$OUT/panel32_ode_step500_eval_config.json
CANDIDATES=ours_kl4rung,ours_mse4rung

mkdir -p "$OUT/logs" "$OUT/candidate_inventory"
cd "$CODE"

"$PY" grids/eval/prepare_ode_step500_eval.py \
  --manifest "$CODE/grids/eval/panel32_locked_v3.json" \
  --source-provenance "$RUNTIME/panel32_portable/panel32_source_provenance.json" \
  --fleet-root "$FLEET" \
  --kl-root /projects/u6ye/u6qf/ode14e_straggler/eval_step500_kl/fleet30s/ours_kl4rung \
  --mse-root /projects/u6ye/u6qf/ode14e_straggler/eval_step500_mse/fleet30s/ours_mse4rung \
  --kl-checkpoint /projects/u6ye/u6qf/ode14e_straggler/run_rollkl10k1a_strict1/action_ode_step0000500.pt \
  --mse-checkpoint /projects/u6ye/u6qf/ode14e_straggler/run_roll10k1a_strict1/action_ode_step0000500.pt \
  --runner "$CODE/grids/eval/ode_panel32_runner.py" \
  --output "$CONFIG" --verify-media \
  >"$OUT/logs/prepare_config.log"

"$PY" grids/eval/panel32_validate_generations.py \
  --config "$CONFIG" --models "$CANDIDATES" \
  --report "$OUT/generation_validation_candidates.json" \
  >"$OUT/logs/generation_validation_candidates.log"

export ARR="$CODE"
export PANEL32_EVAL_CONFIG="$CONFIG"
export FLEET30S_MODELS="$CANDIDATES"
export PYTHONPATH="$CODE/grids/eval:$CODE/code_release${PYTHONPATH:+:$PYTHONPATH}"

"$PY" grids/eval/final_v2_iclr.py --out "$OUT/candidate_inventory" --stage manifest \
  >"$OUT/logs/candidate_manifest.log"
"$PY" grids/eval/final_v2_iclr.py --out "$OUT/candidate_inventory" --stage decode \
  >"$OUT/logs/candidate_decode.log"
"$PY" grids/eval/final_v2_iclr.py --out "$OUT/candidate_inventory" --stage enrich \
  >"$OUT/logs/candidate_enrich.log"

"$PY" - "$STAGE/eval_step500/video_manifest_references.csv" \
  "$OUT/candidate_inventory/video_manifest.csv" "$OUT/video_manifest.csv" \
  "$OUT/candidate_video_manifest.csv" <<'PY'
import os
import sys
from pathlib import Path
import pandas as pd

reference_path, candidate_path, output_path, candidate_output = map(Path, sys.argv[1:])
references = pd.read_csv(reference_path)
candidates = pd.read_csv(candidate_path)
expected_refs = {"ours_no_gan", "lingbot", "dreamx", "matrixgame2", "minwm", "yume5b"}
expected_candidates = {"ours_kl4rung", "ours_mse4rung"}
assert set(references.model) == expected_refs
assert set(candidates.model) == expected_candidates
assert len(references) == 6 * 32 * 9
assert len(candidates) == 2 * 32 * 9
assert candidates.local_video.all() and candidates.decoded_frames.notna().all()
assert (candidates.decoded_frames == candidates.container_frames).all()
combined = pd.concat([references, candidates], ignore_index=True, sort=False)
assert len(combined) == 8 * 32 * 9
assert not combined.duplicated(["scene", "model"]).any()
assert combined.uid.nunique() == 32 and combined.scene.nunique() == 32 * 9
assert (combined.groupby("model").size() == 32 * 9).all()
missing = [path for path in combined.path if not Path(str(path)).is_file()]
assert not missing, missing[:3]
for path, frame in ((candidate_output, candidates), (output_path, combined)):
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
print({"candidate_rows": len(candidates), "combined_rows": len(combined)})
PY

touch "$OUT/logs/SETUP_COMPLETE"
echo "ODE500_EVAL_SETUP_COMPLETE candidates=576 combined_manifest=2304 $(date -Is)"
