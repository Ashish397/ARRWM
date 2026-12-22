#!/bin/bash
# ANCHOR ARM (2026-12-07, user-approved): the PUBLISHED "Ours" (no-GAN, step-1000) checkpoint generated through the
# engine path exactly like the published row and ARM C (arm_c_dmd_mse.sbatch), with ONE change: the inference-time
# statistics anchor (engine carn_seam_affine) switched on via the anchor copy of the runner
# (ours_panel32_anchor.py = pinned ours_panel32.py + --seam-affine / --seam-match-mean, recorded in every sidecar).
#
#   sbatch --export=ALL,ANCHOR_ID=ours_anchorfull025,ANCHOR_TAG=anchorfull025,ANCHOR_LAMBDA=0.25,ANCHOR_MATCH_MEAN=1 anchor_arm.sbatch
#   sbatch --export=ALL,ANCHOR_ID=ours_anchorstd05,ANCHOR_TAG=anchorstd05,ANCHOR_LAMBDA=0.5,ANCHOR_MATCH_MEAN=0 anchor_arm.sbatch
#
# Order: 1. input + pin checks; 2. SELF-CHECK on GPU 0: the anchor runner with --seam-affine 0 must reproduce the
# published ours_nogan video for frodobots-u31 x F (sidecar fingerprint equal + PSNR), else nothing is generated;
# 3. four GPUs x 9 actions, 288 videos; 4. verify every pair (sidecar incl. anchor fields + container frames).
# Resumable: resubmit the same command.
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-anchor
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -euo pipefail
: "${ANCHOR_ID:?}" "${ANCHOR_TAG:?}" "${ANCHOR_LAMBDA:?}" "${ANCHOR_MATCH_MEAN:?}"
case "$ANCHOR_TAG" in *_*) echo "ANCHOR_TAG must not contain '_'"; exit 2 ;; esac
export ARM_C_ID=$ANCHOR_ID ARM_C_TAG=$ANCHOR_TAG
export ARM_C_LABEL="ARRWM DMD nogan + anchor lambda=$ANCHOR_LAMBDA match_mean=$ANCHOR_MATCH_MEAN"
source "${DEC_ENV_DMD:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env_dmd.sh}"
export ENGINE_ROOT
ANCHOR_RUNNER=${ANCHOR_RUNNER:-/projects/u6ye/as1748.u6ye/iclr_dec/code/anchor/ours_panel32_anchor.py}

JOB=${SLURM_JOB_ID:?run under Slurm}
T0=$(date +%s)
LOGS=$ARM_C_DIR/logs
MARKERS=$ARM_C_DIR/shard_markers
SELF=$ARM_C_DIR/selfcheck
STAGE=${DEC_STAGE_DIR:-/tmp/arrwm_dec_${JOB}}
TOTAL=4
MIN_PSNR=${SELFCHECK_MIN_PSNR:-30}

# ---------------------------------------------------------------- 1. checks
for f in "$PY" "$ANCHOR_RUNNER" "$ENGINE_PANEL" "$SOURCE" "$BUNDLES" "$REF_LEAN" \
         "$REF_NOGAN_FLEET/nogan_${SELFCHECK_CONTEXT}_F.mp4" "$REF_NOGAN_FLEET/nogan_${SELFCHECK_CONTEXT}_F.mp4.json" \
         "$DEC_PYDIR/compare_engine_videos.py"; do
  [ -s "$f" ] || dec_die "missing input: $f"
done
[ -d "$WAN_SRC" ] || dec_die "missing Wan directory $WAN_SRC"
[ "$(stat -c %s "$REF_LEAN")" -eq "$REF_LEAN_BYTES" ] || dec_die "published lean checkpoint has the wrong size"
[ "$(sha256sum "$ENGINE_PANEL" | cut -d' ' -f1)" = "$(sha256sum "$PANEL" | cut -d' ' -f1)" ] || dec_die "panel manifests differ between trees"
dec_verify_pins "$ENGINE_ROOT" "${ENGINE_PINS[@]}"
mkdir -p "$ARM_C_FLEET" "$LOGS" "$MARKERS" "$SELF/ours_nogan"
dec_engine_env "$STAGE/inductor"
[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sort -u | wc -l)" -eq 4 ] || dec_die "need four GPUs"
trap 'dec_cleanup_stage "$STAGE"' EXIT
echo "DEC_ANCHOR_START model=$ARM_C_ID tag=$ARM_C_TAG lambda=$ANCHOR_LAMBDA match_mean=$ANCHOR_MATCH_MEAN job=$JOB host=$(hostname) runner_sha256=$(sha256sum "$ANCHOR_RUNNER" | cut -d' ' -f1) $(date -Is)"

mkdir -p "$STAGE/Wan2.1-T2V-1.3B" "$STAGE/inductor"
cp "$WAN_SRC/config.json" "$WAN_SRC/diffusion_pytorch_model.safetensors" "$WAN_SRC/Wan2.1_VAE.pth" "$STAGE/Wan2.1-T2V-1.3B/"
[ "$(stat -c %s "$STAGE/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors")" -eq 5676070424 ] || dec_die "Wan DiT copy truncated"
[ "$(stat -c %s "$STAGE/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")" -eq 507609880 ] || dec_die "Wan VAE copy truncated"
cp "$REF_LEAN" "$STAGE/published_nogan.lean.pt"
LEAN_SHA=$(sha256sum "$STAGE/published_nogan.lean.pt" | cut -d' ' -f1)
[ "$LEAN_SHA" = "$REF_LEAN_SHA256" ] || dec_die "published lean SHA mismatch"
ENGINE_COMMON=(--panel-manifest "$ENGINE_PANEL" --source-provenance "$SOURCE" --bundle-index "$BUNDLES"
  --wan-model-root "$STAGE/Wan2.1-T2V-1.3B" --carn-commit auto)

# ------------------------------------------ 2. self-check (anchor OFF must equal the published video)
if [ -s "$SELF/PASSED" ]; then
  echo "self-check already passed: $(head -n 1 "$SELF/PASSED")"
else
  video=$SELF/ours_nogan/nogan_${SELFCHECK_CONTEXT}_F.mp4
  rm -f "$video" "$video.json"
  CUDA_VISIBLE_DEVICES=0 "$PY" "$ANCHOR_RUNNER" "${ENGINE_COMMON[@]}" --seam-affine 0 --seam-match-mean 1 \
    --checkpoint "$STAGE/published_nogan.lean.pt" --output "$SELF/ours_nogan" --action F \
    --tag nogan --model-label "ARRWM DMD nogan" --shard-index 0 --shard-count 32 \
    >"$LOGS/selfcheck_generate_${JOB}.log" 2>&1 || { tail -n 20 "$LOGS/selfcheck_generate_${JOB}.log"; dec_die "self-check generation failed"; }
  "$PY" "$DEC_PYDIR/compare_engine_videos.py" --new "$video" \
    --published "$REF_NOGAN_FLEET/nogan_${SELFCHECK_CONTEXT}_F.mp4" \
    --min-early-psnr "$MIN_PSNR" --report "$SELF/compare_${JOB}.json" \
    >"$LOGS/selfcheck_compare_${JOB}.log" 2>&1 || { cat "$LOGS/selfcheck_compare_${JOB}.log"; dec_die "self-check FAILED: anchor runner with lambda 0 does not reproduce the published video"; }
  printf 'job=%s date=%s report=%s\n' "$JOB" "$(date -Is)" "$SELF/compare_${JOB}.json" >"$SELF/PASSED"
fi
"$PY" - "$SELF" <<'PY' || true
import json, sys
p = open(f"{sys.argv[1]}/PASSED").read().split("report=")[-1].strip()
d = json.load(open(p)); f, g = d.get("first_chunk", {}), d.get("generated_all", {})
print(f"DEC_ANCHOR_SELFCHECK status={d.get('status')} fingerprint_equal={d.get('sidecar_fingerprint_equal')} "
      f"pixels_identical={d.get('decoded_pixels_identical')} first_chunk_psnr_db={f.get('psnr_db')} "
      f"all_generated_psnr_db={g.get('psnr_db')}")
PY

# ------------------------------------------------------------ 3. generation
run_lane() {
  local gpu=$1 action attempt rc log
  log=$LOGS/shard${gpu}of${TOTAL}.log
  for action in "${DEC_ACTIONS[@]}"; do
    [ -s "$MARKERS/${action}.shard${gpu}of${TOTAL}.COMPLETE" ] && { echo "lane gpu$gpu action $action: marker present"; }
    rc=0
    for attempt in 1 2; do
      rc=0
      echo "=== $(date -Is) job=$JOB gpu=$gpu action=$action attempt=$attempt" >>"$log"
      CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ANCHOR_RUNNER" "${ENGINE_COMMON[@]}" \
        --seam-affine "$ANCHOR_LAMBDA" --seam-match-mean "$ANCHOR_MATCH_MEAN" \
        --checkpoint "$STAGE/published_nogan.lean.pt" --output "$ARM_C_FLEET" --action "$action" \
        --tag "$ARM_C_TAG" --model-label "$ARM_C_LABEL" \
        --shard-index "$gpu" --shard-count "$TOTAL" >>"$log" 2>&1 || rc=$?
      [ "$rc" -eq 0 ] && break
      echo "lane gpu$gpu action $action attempt $attempt FAILED rc=$rc (see $log)"
    done
    [ "$rc" -eq 0 ] || return 1
    printf 'model=%s\naction=%s\nshard=%s/%s\nlean_sha256=%s\nlambda=%s\nmatch_mean=%s\njob_id=%s\ncompleted=%s\n' \
      "$ARM_C_ID" "$action" "$gpu" "$TOTAL" "$LEAN_SHA" "$ANCHOR_LAMBDA" "$ANCHOR_MATCH_MEAN" "$JOB" "$(date -Is)" \
      >"$MARKERS/${action}.shard${gpu}of${TOTAL}.COMPLETE"
    echo "lane gpu$gpu action $action complete $(date -Is)"
  done
}
pids=()
for gpu in 0 1 2 3; do ( run_lane "$gpu" ) & pids+=("$!"); done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
echo "generation lanes finished after $(( $(date +%s) - T0 ))s lane_failure=$failed"

# ---------------------------------------------------------- 4. verification
rc_verify=0
"$PY" - "$ARM_C_FLEET" "$ARM_C_TAG" "$LEAN_SHA" "$ENGINE_PANEL" "$ANCHOR_LAMBDA" "$ANCHOR_MATCH_MEAN" <<'PY' || rc_verify=$?
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
fleet, tag, lean_sha, panel_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
lam, match_mean = float(sys.argv[5]), int(sys.argv[6])
contexts = [c["context_id"] for c in json.load(open(panel_path))["contexts"]]
assert len(contexts) == 32, len(contexts)
actions = ["F", "FR", "R", "BR", "B", "BL", "L", "FL", "N"]
def check(item):
    context, action = item
    video = fleet / f"{tag}_{context}_{action}.mp4"
    sidecar = Path(str(video) + ".json")
    if not video.is_file() or not sidecar.is_file():
        return item, "missing"
    meta = json.loads(sidecar.read_text())
    expected = {"checkpoint_sha256": lean_sha, "carn_commit": True, "generated_frames": 480,
                "total_frames": 513, "denoising_steps": 4, "context_id": context, "action": action,
                "model_tag": tag, "seed_pixel_frames": 33, "seam_affine_lambda": lam,
                "seam_affine_match_mean": match_mean, "runner_variant": "ours_panel32_anchor"}
    wrong = {k: meta.get(k) for k, v in expected.items() if meta.get(k) != v}
    if wrong:
        return item, f"sidecar {wrong}"
    probe = subprocess.run(["ffprobe", "-v", "error", "-threads", "1", "-count_packets", "-select_streams", "v:0",
                            "-show_entries", "stream=nb_read_packets,width,height", "-of", "csv=p=0", str(video)],
                           capture_output=True, text=True)
    if probe.returncode != 0 or probe.stdout.strip() != "832,480,513":
        return item, f"container {probe.stdout.strip()!r} {probe.stderr.strip()[:80]!r}"
    return item, "ok"
with ThreadPoolExecutor(max_workers=16) as pool:
    results = list(pool.map(check, [(c, a) for c in contexts for a in actions]))
bad = [(item, why) for item, why in results if why != "ok"]
print(f"DEC_ANCHOR_VERIFY ok={len(results) - len(bad)}/288 bad={len(bad)}")
parked = fleet / "_orphans"
for (context, action), why in bad:
    print(f"  BAD {tag}_{context}_{action}: {why}")
    if why != "missing":
        parked.mkdir(exist_ok=True)
        for path in (fleet / f"{tag}_{context}_{action}.mp4", fleet / f"{tag}_{context}_{action}.mp4.json"):
            if path.exists():
                path.replace(parked / f"{path.name}.{int(time.time())}")
sys.exit(0 if not bad else 2)
PY
if [ "$failed" -ne 0 ] || [ "$rc_verify" -ne 0 ]; then
  echo "DEC_ANCHOR_INCOMPLETE lane_failure=$failed verify_rc=$rc_verify: resubmit the same command to resume"; exit 1
fi
printf 'videos=288\nlean_sha256=%s\nlambda=%s\nmatch_mean=%s\njob_id=%s\ncompleted=%s\n' \
  "$LEAN_SHA" "$ANCHOR_LAMBDA" "$ANCHOR_MATCH_MEAN" "$JOB" "$(date -Is)" >"$ARM_C_DIR/GENERATION_COMPLETE"
echo "DEC_ANCHOR_COMPLETE videos=288 output=$ARM_C_FLEET elapsed=$(( $(date +%s) - T0 ))s"
