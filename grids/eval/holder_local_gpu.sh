#!/bin/bash
# Run the staged workstation ICLR fleets inside an already allocated u6qf holder.
set -u
R=/lus/lfs1aip2/scratch/u6qf/as1748.u6qf/ARRWM_straggler
export ARR="$R/eval30s_check/ARR"
export OURS30S_DIR="$R/_logs/ours30s/out"
export SEED65_DIR="$R/eval30s_check/ARR/analysis/eval_final/seed65_e1"
export HF_HOME="$R/iclrv3_hf_cache"
export TORCH_HOME="$R/torch_home"
export HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
OUT="$R/ARRWM/grids/eval/out_iclr_final_v3_localremote_20260917"
PY="$R/miniforge3/envs/arrwm/bin/python3.10"
cd "$R/ARRWM"

# The transfer runs independently of the holder. Avoid recording failed rows
# against files that have not arrived yet.
while ! "$PY" - "$OUT/video_manifest.csv" <<'PY'
from pathlib import Path
import pandas as pd
import sys
m = pd.read_csv(sys.argv[1])
assert len(m) == 2016
assert all(Path(r.path).is_file() and Path(r.path).stat().st_size == int(r.bytes)
           for r in m.itertuples())
PY
do
  echo "waiting for 2,016 staged workstation clips $(date)"
  sleep 60
done

(
  CUDA_VISIBLE_DEVICES=0 "$PY" grids/eval/final_v3_quality_gpu.py --out "$OUT" --metric conjuration --start-index 1008 > "$OUT/conjuration_tail.log" 2>&1 || exit 1
  CUDA_VISIBLE_DEVICES=0 "$PY" grids/eval/final_v2_style.py --out "$OUT" --shard-index 0 --shard-count 1 > "$OUT/style_full.log" 2>&1
) & p0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" grids/eval/final_v2_control.py --out "$OUT" --shard-index 0 --shard-count 2 > "$OUT/control_full.log" 2>&1 & p1=$!
(
  CUDA_VISIBLE_DEVICES=2 "$PY" grids/eval/final_v3_quality_gpu.py --out "$OUT" --metric conjuration --end-index 1008 > "$OUT/conjuration_head.log" 2>&1 || exit 1
  CUDA_VISIBLE_DEVICES=2 "$PY" grids/eval/final_v2_control.py --out "$OUT" --shard-index 1 --shard-count 2 > "$OUT/control_shard1.log" 2>&1
) & p2=$!
(
  CUDA_VISIBLE_DEVICES=3 "$PY" grids/eval/final_v3_quality_gpu.py --out "$OUT" --metric geometry > "$OUT/geometry_full.log" 2>&1
) & p3=$!
status=0
for p in "$p0" "$p1" "$p2" "$p3"; do wait "$p" || status=1; done
echo "local_gpu_exit=$status $(date)"
exit "$status"
