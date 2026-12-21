#!/bin/bash
set -u
R=/lus/lfs1aip2/scratch/u6qf/as1748.u6qf/ARRWM_straggler
export ARR="$R/ARRWM"
export OURS30S_DIR="$R/_logs/ours30s/out"
export SEED65_DIR="$R/eval30s_check/ARR/analysis/eval_final/seed65_e1"
export HF_HOME="$R/iclrv3_hf_cache"
export TORCH_HOME="$R/torch_home"
export HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
OUT="$ARR/grids/eval/out_iclr_final_v3_remote_20260917"
PY="$R/miniforge3/envs/arrwm/bin/python3.10"
cd "$ARR"
(
  CUDA_VISIBLE_DEVICES=0 "$PY" grids/eval/final_v2_style.py --out "$OUT" --shard-index 0 --shard-count 1 > "$OUT/style_resume.log" 2>&1 || exit 1
  CUDA_VISIBLE_DEVICES=0 "$PY" grids/eval/final_v3_quality_gpu.py --out "$OUT" --metric conjuration --start-index 1152 > "$OUT/conjuration_tail.log" 2>&1
) & p0=$!
CUDA_VISIBLE_DEVICES=1 "$PY" grids/eval/final_v2_control.py --out "$OUT" --shard-index 0 --shard-count 1 > "$OUT/control_resume.log" 2>&1 & p1=$!
CUDA_VISIBLE_DEVICES=2 "$PY" grids/eval/final_v3_quality_gpu.py --out "$OUT" --metric conjuration --end-index 1152 > "$OUT/conjuration_head.log" 2>&1 & p2=$!
CUDA_VISIBLE_DEVICES=3 "$PY" grids/eval/final_v3_quality_gpu.py --out "$OUT" --metric geometry > "$OUT/geometry_resume.log" 2>&1 & p3=$!
status=0
for p in "$p0" "$p1" "$p2" "$p3"; do wait "$p" || status=1; done
for kind in style control geometry conjuration_head conjuration_tail; do
  f="$OUT/${kind}_resume.log"
  [ -f "$f" ] || f="$OUT/${kind}.log"
  echo "$kind"; tail -2 "$f" 2>/dev/null || true
done
echo "gpu_resume_exit=$status"
exit "$status"
