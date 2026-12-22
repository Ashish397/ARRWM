#!/bin/bash
# Smoke test for the December panel arms.  One GPU by default (sub-node job);
# with --gpus=2 Arm B runs on its own GPU and the test finishes sooner.
# Prints one "SMOKE_CHECK <name> PASS|FAIL ..." line per check and exits
# non-zero if any check fails.
#
# Checks
#   inputs           all inputs exist; pinned runner hash unchanged
#   env_import       scratch env imports (torch+CUDA, diffusers, transformers, timm, cv2, ffmpeg)
#   kl500_regen      regenerate ONE published step-500 KL video through the
#                    runtime tree and compare with the archived one
#   arm_a_video      Arm A (step-0 checkpoint, unchanged runner) for u31 x F
#   step0_is_teacher step-0 generator tensors == merged teacher (in-memory)
#   arm_b_noise      Arm B chunks start from the same noise as the 4-step rows
#   arm_b_video_F/R  Arm B (teacher, 20 Euler steps) for u31 x F and R, 40 chunks
#   arm_b_latents    per-chunk latent statistics stay finite / non-degenerate
#   scoring_e2e      generalised scoring pipeline end to end on those videos
#
# The Arm A / Arm B smoke videos are written to the FINAL fleet directories, so
# the full runs retain them (same sidecar fingerprint) instead of redoing them.
#
#   sbatch dec_smoke.sbatch            # 1 GPU, <= 30 min
#   sbatch --gpus=2 dec_smoke.sbatch   # 2 GPUs, ~18 min, more timing headroom
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --mem=110G
#SBATCH --time=00:30:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -uo pipefail
source "${DEC_ENV:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env.sh}"

T0=$(date +%s)
JOB=${SLURM_JOB_ID:?run under Slurm}
SMOKE=$DEC_ROOT/smoke
RUN=$SMOKE/job_$JOB
CONTEXT=frodobots-u31                 # shard 0 of 32 in the locked panel order
KL_OUT=$SMOKE/kl500_regen/ours_kl4rung
A_OUT=$DEC_ROOT/$ARM_A_ID/fleet30s/$ARM_A_ID
B_OUT=$DEC_ROOT/$ARM_B_ID/fleet30s/$ARM_B_ID
mkdir -p "$RUN" "$KL_OUT" "$A_OUT" "$B_OUT"
FAILS=0
check() {   # check NAME PASS|FAIL detail...
  local name=$1 status=$2; shift 2
  echo "SMOKE_CHECK $name $status $*"
  [ "$status" = PASS ] || FAILS=$((FAILS + 1))
}
elapsed() { echo $(( $(date +%s) - T0 )); }
END=$(dec_job_end_epoch); [ "$END" -gt 0 ] || END=$((T0 + 1800))

echo "DEC_SMOKE_START job=$JOB host=$(hostname) $(date -Is)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
NGPU=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sort -u | wc -l)
GPU_A=0; GPU_B=0; SCORE_GPU_LIST="0"
if [ "$NGPU" -ge 2 ]; then GPU_B=1; SCORE_GPU_LIST="0 1"; fi

# ------------------------------------------------------------------ inputs
missing=""
for f in "$PY" "$RUNNER" "$PANEL" "$SOURCE" "$BUNDLES" "$GEN_CONFIG" "$TEACHER_CKPT" \
         "$STEP0_CKPT" "$KL500_CKPT" "$KL500_FLEET/ours_kl4rung_${CONTEXT}_F.mp4" \
         "$DEC_PYDIR/teacher_panel32_runner.py" "$DEC_PYDIR/compare_videos.py" \
         "$DEC_PYDIR/score_tools.py" "$DEC_SCRIPTS/dec_score_run.sh" "$DEC_DINO" "$DEC_COTRACKER"; do
  [ -s "$f" ] || missing="$missing $f"
done
runner_sha=$(sha256sum "$RUNNER" | cut -d' ' -f1)
if [ -z "$missing" ] && [ "$runner_sha" = "$RUNNER_SHA256" ]; then
  check inputs PASS "runner_sha256=$runner_sha"
else
  check inputs FAIL "missing=[$missing] runner_sha256=$runner_sha expected=$RUNNER_SHA256"
  echo "DEC_SMOKE_RESULT FAIL checks_failed=$FAILS"; exit 1
fi

# -------------------------------------------------------------- env import
dec_generation_env
if "$PY" - >"$RUN/env_import.log" 2>&1 <<'PY'
import subprocess, sys
import torch, torchvision, diffusers, transformers, timm, cv2, peft, pandas, numpy, lmdb, omegaconf, einops
assert torch.cuda.is_available(), "CUDA not available"
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite((x @ x).float()).all()
for tool in ("ffmpeg", "ffprobe"):
    subprocess.run([tool, "-version"], check=True, capture_output=True)
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda,
      "gpu", torch.cuda.get_device_name(0), "diffusers", diffusers.__version__,
      "transformers", transformers.__version__, "timm", timm.__version__, "cv2", cv2.__version__)
PY
then check env_import PASS "$(tail -n 1 "$RUN/env_import.log")"
else check env_import FAIL "$(tail -n 3 "$RUN/env_import.log" | tr '\n' ' ')"
     echo "DEC_SMOKE_RESULT FAIL checks_failed=$FAILS"; exit 1
fi

# ------------------------------------------------------------- generation
RUNNER_COMMON=(--panel-manifest "$PANEL" --source-provenance "$SOURCE" --bundle-index "$BUNDLES"
  --teacher-checkpoint "$TEACHER_CKPT" --config "$GEN_CONFIG" --wan-model-root "$RT"
  --action F --shard-count 32 --shard-index 0)

dec_park_orphans "$KL_OUT" 0
dec_park_orphans "$A_OUT" 0
(
  CUDA_VISIBLE_DEVICES=$GPU_A "$PY" "$RUNNER" "${RUNNER_COMMON[@]}" \
    --checkpoint "$KL500_CKPT" --output "$KL_OUT" \
    --model-id ours_kl4rung --objective local_kl >"$RUN/kl500_regen.log" 2>&1
) & pid_kl=$!
(
  CUDA_VISIBLE_DEVICES=$GPU_A "$PY" "$RUNNER" "${RUNNER_COMMON[@]}" \
    --checkpoint "$STEP0_CKPT" --output "$A_OUT" \
    --model-id "$ARM_A_ID" --objective undistilled_step0 >"$RUN/arm_a.log" 2>&1
) & pid_a=$!

run_arm_b() {
  # Leave nine minutes of the allocation for scoring: Arm B stops STARTING
  # videos after this deadline (its check then reports the missing video).
  CUDA_VISIBLE_DEVICES=$GPU_B "$PY" "$DEC_PYDIR/teacher_panel32_runner.py" \
    --panel-manifest "$PANEL" --source-provenance "$SOURCE" --bundle-index "$BUNDLES" \
    --teacher-checkpoint "$TEACHER_CKPT" --config "$GEN_CONFIG" --wan-model-root "$RT" \
    --output "$B_OUT" --model-id "$ARM_B_ID" --objective teacher_euler --steps 20 \
    --contexts "$CONTEXT" --actions F,R \
    --verify-step0 "$STEP0_CKPT" --verify-noise \
    --deadline-epoch $((END - 540)) --estimated-video-seconds 60 \
    --report "$RUN/arm_b_report.json" >"$RUN/arm_b.log" 2>&1
}
rc_b=0
if [ "$NGPU" -ge 2 ]; then ( run_arm_b ) & pid_b=$!; fi
rc_kl=0; wait "$pid_kl" || rc_kl=$?
rc_a=0; wait "$pid_a" || rc_a=$?
echo "4-step generations finished after $(elapsed)s (kl rc=$rc_kl, arm A rc=$rc_a)"
if [ "$NGPU" -ge 2 ]; then wait "$pid_b" || rc_b=$?; else run_arm_b || rc_b=$?; fi
echo "Arm B finished after $(elapsed)s (rc=$rc_b)"

# kl500_regen
if [ "$rc_kl" -eq 0 ] && "$PY" "$DEC_PYDIR/compare_videos.py" \
     --new "$KL_OUT/ours_kl4rung_${CONTEXT}_F.mp4" \
     --archived "$KL500_FLEET/ours_kl4rung_${CONTEXT}_F.mp4" \
     --report "$RUN/kl500_compare.json" >"$RUN/kl500_compare.log" 2>&1; then status=PASS; else status=FAIL; fi
detail=$("$PY" - "$RUN/kl500_compare.json" 2>/dev/null <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
g, f = d.get("generated_all", {}), d.get("first_chunk", {})
print(f"bit_exact={d.get('bit_exact_generation')} fingerprint_equal={d.get('sidecar', {}).get('contract_fingerprint', {}).get('equal')} "
      f"first_chunk_psnr_db={f.get('psnr_db')} first_chunk_max_abs={f.get('max_abs_diff')} "
      f"all_generated_psnr_db={g.get('psnr_db')} all_generated_max_abs={g.get('max_abs_diff')} "
      f"gen_seconds_new={d.get('generation_seconds', {}).get('new')} failures={d.get('failures')}")
PY
)
check kl500_regen "$status" "runner_rc=$rc_kl ${detail:-see $RUN/kl500_regen.log}"

# arm_a_video
A_VIDEO=$A_OUT/${ARM_A_ID}_${CONTEXT}_F.mp4
detail=$("$PY" - "$A_VIDEO.json" 2>/dev/null <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ok = (d.get("student_checkpoint_embedded_step") == 0 and d.get("generated_pixel_frames") == 480
      and d.get("total_pixel_frames") == 513 and d.get("denoising_rungs") == [1000.0, 625.0, 357.142857, 208.333333])
print(("OK " if ok else "BAD ") + f"embedded_step={d.get('student_checkpoint_embedded_step')} "
      f"checkpoint_sha256={str(d.get('checkpoint_sha256'))[:16]} generation_seconds={d.get('generation_seconds')} "
      f"seed={d.get('sampling_seed')}")
PY
)
if [ "$rc_a" -eq 0 ] && [ -s "$A_VIDEO" ] && [ "${detail%% *}" = OK ]; then
  check arm_a_video PASS "$detail"
else
  check arm_a_video FAIL "runner_rc=$rc_a ${detail:-see $RUN/arm_a.log}"
fi

# Arm B checks from its report
"$PY" - "$RUN/arm_b_report.json" "$ARM_B_ID" "$CONTEXT" >"$RUN/arm_b_checks.txt" 2>"$RUN/arm_b_checks.err" <<'PY'
import json, sys
path, model, context = sys.argv[1:]
try:
    d = json.load(open(path))
except Exception as exc:
    for name in ("step0_is_teacher", "arm_b_noise", "arm_b_video_F", "arm_b_video_R", "arm_b_latents"):
        print(f"{name} FAIL no report ({exc!r})")
    raise SystemExit(0)
s = d.get("step0_check")
if s:
    g = s["groups"].get("generator", {})
    print("step0_is_teacher", "PASS" if s["status"] == "pass" else "FAIL",
          f"tier={s['tier']} embedded_step={s['embedded_step']} generator_tensors={g.get('tensors')} "
          f"exact={g.get('exact')} within_bf16_ulp={g.get('within_one_bf16_ulp')} different={g.get('different')} "
          f"max_abs_diff={g.get('max_abs_diff')} worst_key={g.get('worst_key')} dtypes={g.get('model_dtypes')}")
else:
    print("step0_is_teacher FAIL check did not run")
n = d.get("noise_check")
if n:
    print("arm_b_noise", "PASS" if n["status"] == "pass" else "FAIL",
          f"expected={n['expected_first3']} observed={n['observed_first3']}")
else:
    print("arm_b_noise FAIL check did not run")
videos = {v["video"]: v for v in d.get("videos", [])}
stats_ok, stats_detail = True, []
for action in ("F", "R"):
    v = videos.get(f"{model}_{context}_{action}.mp4")
    if not v:
        print(f"arm_b_video_{action} FAIL not produced (deadline or error)")
        stats_ok = False
        continue
    note = " (retained from an earlier job; sidecar fingerprint verified)" if v["status"] == "retained" else ""
    print(f"arm_b_video_{action} PASS sampling_seconds={v['sampling_seconds']:.1f} "
          f"total_seconds={v['generation_seconds']:.1f} sec_per_chunk_median={v['seconds_per_chunk_median']:.2f}{note}")
    if v.get("min_chunk_latent_std") is None:
        stats_ok = False
        stats_detail.append(f"{action}: chunk statistics file missing")
        continue
    ratio = v["last_chunk_latent_std"] / max(v["first_chunk_latent_std"], 1e-9)
    floor = v["min_chunk_latent_std"] / max(v["first_chunk_latent_std"], 1e-9)
    good = 0.25 <= ratio <= 4.0 and floor >= 0.1 and v["max_chunk_absmax"] < 50 and v["x0_consistency_max_abs"] < 0.25
    stats_ok &= good
    stats_detail.append(f"{action}: std first={v['first_chunk_latent_std']:.4f} last={v['last_chunk_latent_std']:.4f} "
                        f"min={v['min_chunk_latent_std']:.4f} absmax={v['max_chunk_absmax']:.2f} "
                        f"x0_consistency={v['x0_consistency_max_abs']:.4f}")
print("arm_b_latents", "PASS" if stats_ok and stats_detail else "FAIL",
      "; ".join(stats_detail) or "no video statistics")
gen = [v for v in d.get("videos", []) if v.get("generation_seconds")]
if gen:
    per_video = sum(v["generation_seconds"] for v in gen) / len(gen)
    print(f"INFO arm_b_estimate seconds_per_video={per_video:.0f} full_arm_node_hours={288 * per_video / 4 / 3600:.2f} "
          f"(one node, four GPUs, excluding ~3 min staging/model load)")
PY
while IFS= read -r line; do
  name=${line%% *}; rest=${line#* }
  if [ "$name" = INFO ]; then echo "SMOKE_INFO $rest"; else check "$name" "${rest%% *}" "${rest#* }"; fi
done <"$RUN/arm_b_checks.txt"
[ -s "$RUN/arm_b_checks.txt" ] || check arm_b FAIL "no check output; rc=$rc_b see $RUN/arm_b.log"
[ "$rc_b" -eq 0 ] || echo "SMOKE_INFO arm_b_runner_rc=$rc_b (3 = a video was skipped for the deadline, 4 = step-0 differs, 5 = noise mismatch)"
grep -h "\[teacher-panel32\]\[chunk\]" "$RUN/arm_b.log" | awk 'NR<=6 || /chunk=(19|39)/' | sed 's/^/SMOKE_INFO /'

# --------------------------------------------------------------- scoring
candidates=""
[ -s "$A_VIDEO" ] && [ -s "$A_VIDEO.json" ] && candidates=$ARM_A_ID
if ls "$B_OUT"/${ARM_B_ID}_${CONTEXT}_*.mp4.json >/dev/null 2>&1; then candidates=${candidates:+$candidates,}$ARM_B_ID; fi
remaining=$((END - $(date +%s)))
if [ -z "$candidates" ]; then
  check scoring_e2e FAIL "no candidate video to score"
elif [ "$remaining" -lt 300 ]; then
  check scoring_e2e FAIL "only ${remaining}s of walltime left; rerun the smoke test (generated videos are retained)"
else
  export CANDIDATES=$candidates SCORE_OUT=$RUN/scoring SUBSET_UIDS=$CONTEXT ALLOW_MISSING=1
  export SCORE_GPUS="$SCORE_GPU_LIST" GPU_SHARDS=1 CPU_SHARDS=1 SCORE_STREAMS=2 DR_PARALLEL=14
  rc_s=0
  bash "$DEC_SCRIPTS/dec_score_run.sh" >"$RUN/scoring.log" 2>&1 || rc_s=$?
  detail=$("$PY" - "$RUN/scoring" 2>&1 <<'PY'
import sys
from pathlib import Path
import pandas as pd
out = Path(sys.argv[1])
videos = pd.read_csv(out / "candidate_video_manifest.csv")
table = pd.read_csv(out / "provisional_auto_axes.csv")
expected = len(videos) * (4 * 5 + 1)
metrics = sorted(table.metric.unique())
ok = len(table) == expected and metrics == ["control", "geometry", "hf", "relocation_direct_6s", "style"] \
    and table.failed.isin([0, 1]).all()
for name in ("control_windows.csv", "style_windows.csv", "geometry_windows.csv", "relocation_pair_evidence.csv",
             "conjuration_v2_audit/conjuration_v2_adjudication.csv",
             "conjuration_v2_full_window/full_window_scores.csv", "long_relocation/long_relocation_rows.csv"):
    ok &= (out / name).is_file()
print(("OK " if ok else "BAD ") + f"candidate_videos={len(videos)} provisional_rows={len(table)}/{expected} metrics={metrics}")
PY
)
  if [ "$rc_s" -eq 0 ] && [ "${detail%% *}" = OK ]; then
    check scoring_e2e PASS "$detail out=$RUN/scoring"
    sed -n '/^ *model /,$p' "$RUN/scoring/logs/provisional_auto_axes.log" | head -n 40 | sed 's/^/SMOKE_INFO /'
  else
    check scoring_e2e FAIL "rc=$rc_s $(echo "$detail" | tail -n 1) ; see $RUN/scoring.log"
    tail -n 30 "$RUN/scoring.log" | sed 's/^/SMOKE_INFO /'
  fi
fi

echo "DEC_SMOKE_ELAPSED $(elapsed)s gpus=$NGPU"
if [ "$FAILS" -eq 0 ]; then
  echo "DEC_SMOKE_RESULT PASS all checks passed (logs: $RUN)"; exit 0
fi
echo "DEC_SMOKE_RESULT FAIL checks_failed=$FAILS (logs: $RUN)"; exit 1
