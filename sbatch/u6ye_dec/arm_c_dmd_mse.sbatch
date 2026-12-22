#!/bin/bash
# ARM C -- the DMD model trained from the MSE ODE checkpoint, generated through
# the SAME engine path as the published "Ours" (no-GAN) row:
#   interactive/external_models/ours_panel32.py + interactive/engine.py from the
#   scratch tree (hash-pinned), invoked like sbatch/u6qf/ours_panel32_holder_action.sh
#   did for arm "nogan": --carn-commit auto (commit ON, engine defaults alpha
#   0.125 / cap 0.015 / levels 1..16), 4 denoising steps, 9-latent seed bundles,
#   seed = first32bits(sha256(context_id)), Wan VAE decode.  Only the checkpoint,
#   the tag and the output directory differ.
#
# Order inside the ONE job (no extra node, fail fast):
#   1. pinned-file and input checks (no GPU);
#   2. in parallel: (a) SELF-CHECK on GPU 0 -- regenerate the published
#      ours_nogan video for frodobots-u31 x F from the PUBLISHED lean checkpoint
#      and compare sidecar fingerprint + PSNR; (b) on CPU, write the lean copy of
#      the new step-1000 checkpoint with the engine's own save_lean_checkpoint
#      and verify it against the published lean file;
#      either failure stops the job before any of the 288 rollouts;
#   3. four GPUs, each 8 contexts x 9 actions (one process per action, exactly
#      like the published holder action), tag "mseinit";
#   4. verify 288 videos (sidecar checkpoint/commit/frames + container frame count).
# Resumable: resubmit the same command.  A video is skipped only if its sidecar
# names the same checkpoint SHA, panel, action and prompt; the self-check and
# the lean conversion are skipped once their marker/output exists.  The
# shard_markers/ files are a record only and are never used to skip work.
#
#   sbatch arm_c_dmd_mse.sbatch            (add --exclusive / --dependency as needed)
#
#SBATCH --account=brics.u6ye
#SBATCH --partition=workq
#SBATCH --job-name=dec-armC-dmdmse
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=4
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --output=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.out
#SBATCH --error=/projects/u6ye/as1748.u6ye/iclr_dec/slurm/%x_%j.err

set -euo pipefail
source "${DEC_ENV_DMD:-/projects/u6ye/as1748.u6ye/iclr_dec/code/sbatch/u6ye_dec/dec_env_dmd.sh}"

JOB=${SLURM_JOB_ID:?run under Slurm}
T0=$(date +%s)
LOGS=$ARM_C_DIR/logs
MARKERS=$ARM_C_DIR/shard_markers
SELF=$ARM_C_DIR/selfcheck
STAGE=${DEC_STAGE_DIR:-/tmp/arrwm_dec_${JOB}}
TOTAL=4
MIN_PSNR=${SELFCHECK_MIN_PSNR:-30}

# ---------------------------------------------------------------- 1. checks
for f in "$PY" "$ENGINE_SCRIPT" "$ENGINE_PANEL" "$SOURCE" "$BUNDLES" "$REF_LEAN" \
         "$REF_NOGAN_FLEET/nogan_${SELFCHECK_CONTEXT}_F.mp4" "$REF_NOGAN_FLEET/nogan_${SELFCHECK_CONTEXT}_F.mp4.json" \
         "$DEC_PYDIR/make_lean_checkpoint.py" "$DEC_PYDIR/compare_engine_videos.py"; do
  [ -s "$f" ] || dec_die "missing input: $f"
done
[ -d "$WAN_SRC" ] || dec_die "missing Wan directory $WAN_SRC"
[ "$(stat -c %s "$REF_LEAN")" -eq "$REF_LEAN_BYTES" ] || dec_die "published lean checkpoint has the wrong size"
[ "$(sha256sum "$ENGINE_PANEL" | cut -d' ' -f1)" = "$(sha256sum "$PANEL" | cut -d' ' -f1)" ] || dec_die "panel manifests differ between trees"
dec_verify_pins "$ENGINE_ROOT" "${ENGINE_PINS[@]}"
FULL_CKPT=$(dec_resolve_arm_c_ckpt)
mkdir -p "$ARM_C_FLEET" "$LOGS" "$MARKERS" "$SELF/ours_nogan" "$(dirname "$ARM_C_LEAN")"
dec_engine_env "$STAGE/inductor"
[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sort -u | wc -l)" -eq 4 ] || dec_die "need four GPUs"
trap 'dec_cleanup_stage "$STAGE"' EXIT
echo "DEC_ARM_C_START model=$ARM_C_ID tag=$ARM_C_TAG job=$JOB host=$(hostname) full_ckpt=$FULL_CKPT $(date -Is)"

# Stage the hot, immutable assets once (about 9 GB), as the published runs did.
mkdir -p "$STAGE/Wan2.1-T2V-1.3B" "$STAGE/inductor"
cp "$WAN_SRC/config.json" "$WAN_SRC/diffusion_pytorch_model.safetensors" "$WAN_SRC/Wan2.1_VAE.pth" "$STAGE/Wan2.1-T2V-1.3B/"
[ "$(stat -c %s "$STAGE/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors")" -eq 5676070424 ] || dec_die "Wan DiT copy truncated"
[ "$(stat -c %s "$STAGE/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")" -eq 507609880 ] || dec_die "Wan VAE copy truncated"
ENGINE_COMMON=(--panel-manifest "$ENGINE_PANEL" --source-provenance "$SOURCE" --bundle-index "$BUNDLES"
  --wan-model-root "$STAGE/Wan2.1-T2V-1.3B" --carn-commit auto)

# ------------------------------------------ 2a. self-check (GPU 0, background)
selfcheck() {
  local video=$SELF/ours_nogan/nogan_${SELFCHECK_CONTEXT}_F.mp4
  if [ -s "$SELF/PASSED" ] && [ "${SELFCHECK_FORCE:-0}" != 1 ]; then
    echo "self-check already passed: $(head -n 1 "$SELF/PASSED")"; return 0
  fi
  if [ "${SELFCHECK_FORCE:-0}" = 1 ]; then
    mkdir -p "$SELF/_previous"
    for f in "$video" "$video.json"; do [ ! -e "$f" ] || mv "$f" "$SELF/_previous/$(basename "$f").$(date +%s)"; done
  fi
  cp "$REF_LEAN" "$STAGE/published_nogan.lean.pt"
  [ "$(sha256sum "$STAGE/published_nogan.lean.pt" | cut -d' ' -f1)" = "$REF_LEAN_SHA256" ] || { echo "published lean SHA mismatch"; return 1; }
  CUDA_VISIBLE_DEVICES=0 "$PY" "$ENGINE_SCRIPT" "${ENGINE_COMMON[@]}" \
    --checkpoint "$STAGE/published_nogan.lean.pt" --output "$SELF/ours_nogan" --action F \
    --tag nogan --model-label "ARRWM DMD nogan" --shard-index 0 --shard-count 32 \
    >"$LOGS/selfcheck_generate_${JOB}.log" 2>&1 || { echo "self-check generation failed"; tail -n 20 "$LOGS/selfcheck_generate_${JOB}.log"; return 1; }
  "$PY" "$DEC_PYDIR/compare_engine_videos.py" --new "$video" \
    --published "$REF_NOGAN_FLEET/nogan_${SELFCHECK_CONTEXT}_F.mp4" \
    --min-early-psnr "$MIN_PSNR" --report "$SELF/compare_${JOB}.json" \
    >"$LOGS/selfcheck_compare_${JOB}.log" 2>&1 || { echo "self-check comparison FAILED"; cat "$LOGS/selfcheck_compare_${JOB}.log"; return 1; }
  printf 'job=%s date=%s report=%s\n' "$JOB" "$(date -Is)" "$SELF/compare_${JOB}.json" >"$SELF/PASSED"
}
( selfcheck ) >"$LOGS/selfcheck_${JOB}.out" 2>&1 & pid_self=$!

# ------------------------------------------------- 2b. lean checkpoint (CPU)
rc_lean=0
"$PY" "$DEC_PYDIR/make_lean_checkpoint.py" --engine-root "$ENGINE_ROOT" \
  --full "$FULL_CKPT" --out "$ARM_C_LEAN" --reference-lean "$REF_LEAN" \
  --report "$ARM_C_DIR/ckpt/lean_report.json" ${ARM_C_ALLOW_STEP_MISMATCH:+--allow-step-mismatch} \
  >"$LOGS/make_lean_${JOB}.log" 2>&1 || rc_lean=$?
rc_self=0; wait "$pid_self" || rc_self=$?
cat "$LOGS/selfcheck_${JOB}.out"
"$PY" - "$SELF" "$JOB" <<'PY' || true
import json, os, sys
path = f"{sys.argv[1]}/compare_{sys.argv[2]}.json"            # this job's comparison
if not os.path.exists(path) and os.path.exists(f"{sys.argv[1]}/PASSED"):
    path = open(f"{sys.argv[1]}/PASSED").read().split("report=")[-1].strip()   # earlier job's
if os.path.exists(path):
    d = json.load(open(path))
    f, g = d.get("first_chunk", {}), d.get("generated_all", {})
    print(f"DEC_ARM_C_SELFCHECK status={d.get('status')} fingerprint_equal={d.get('sidecar_fingerprint_equal')} "
          f"file_identical={d.get('file_sha256_equal')} pixels_identical={d.get('decoded_pixels_identical')} "
          f"first_chunk_psnr_db={f.get('psnr_db')} first_chunk_max_abs={f.get('max_abs_diff')} "
          f"all_generated_psnr_db={g.get('psnr_db')} all_generated_max_abs={g.get('max_abs_diff')} "
          f"seconds_new={d.get('generation_seconds', {}).get('new')} failures={d.get('failures')}")
PY
grep -E '"(status|problems|warnings|step|lean_sha256|seconds|written_now)"' "$LOGS/make_lean_${JOB}.log" | tr -d '\n' | sed 's/  */ /g; s/^/DEC_ARM_C_LEAN /'; echo
[ "$rc_self" -eq 0 ] || dec_die "self-check failed (rc=$rc_self): the engine path does not reproduce the published ours_nogan video; nothing else was generated"
[ "$rc_lean" -eq 0 ] || { tail -n 30 "$LOGS/make_lean_${JOB}.log" >&2; dec_die "lean checkpoint conversion/verification failed (rc=$rc_lean)"; }
LEAN_SHA=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["lean_sha256"])' "$ARM_C_DIR/ckpt/lean_report.json")
cp "$ARM_C_LEAN" "$STAGE/${ARM_C_TAG}.lean.pt"
[ "$(sha256sum "$STAGE/${ARM_C_TAG}.lean.pt" | cut -d' ' -f1)" = "$LEAN_SHA" ] || dec_die "staged lean checkpoint SHA mismatch"
{ echo "model_id=$ARM_C_ID"; echo "tag=$ARM_C_TAG"; echo "full_checkpoint=$FULL_CKPT"
  echo "full_bytes=$(stat -c %s "$FULL_CKPT")"; echo "lean_checkpoint=$ARM_C_LEAN"; echo "lean_sha256=$LEAN_SHA"
  echo "job=$JOB"; echo "date=$(date -Is)"; echo "--- marker $DMD_DONE_MARKER"; cat "$DMD_DONE_MARKER" 2>/dev/null || true
} >"$ARM_C_DIR/CHECKPOINT_PROVENANCE_${JOB}.txt"
echo "self-check and lean checkpoint ready after $(( $(date +%s) - T0 ))s; lean_sha256=$LEAN_SHA"

# ------------------------------------------------------------ 3. generation
# (shard, action) pairs whose eight videos already exist with sidecars naming
# THIS lean checkpoint are skipped without loading the model; everything else is
# decided per video by ours_panel32.py itself.
COMPLETE_PAIRS=$("$PY" - "$ARM_C_FLEET" "$ARM_C_TAG" "$LEAN_SHA" "$ENGINE_PANEL" "$TOTAL" <<'PY'
import json, sys
from pathlib import Path
fleet, tag, lean_sha, panel_path, total = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
contexts = [c["context_id"] for c in json.load(open(panel_path))["contexts"]]
done = []
for shard in range(total):
    for action in ["F", "FR", "R", "BR", "B", "BL", "L", "FL", "N"]:
        ok = True
        for context in contexts[shard::total]:
            video = fleet / f"{tag}_{context}_{action}.mp4"
            sidecar = Path(str(video) + ".json")
            if not (video.is_file() and sidecar.is_file()
                    and json.loads(sidecar.read_text()).get("checkpoint_sha256") == lean_sha):
                ok = False
                break
        if ok:
            done.append(f"{shard}:{action}")
print(" ".join(done))
PY
)
echo "already complete (shard:action): ${COMPLETE_PAIRS:-none}"

run_lane() {
  local gpu=$1 action attempt rc log
  log=$LOGS/shard${gpu}of${TOTAL}.log
  for action in "${DEC_ACTIONS[@]}"; do
    case " $COMPLETE_PAIRS " in *" $gpu:$action "*) echo "lane gpu$gpu action $action: already complete"; continue ;; esac
    rc=0
    for attempt in 1 2; do
      rc=0
      echo "=== $(date -Is) job=$JOB gpu=$gpu action=$action attempt=$attempt" >>"$log"
      CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ENGINE_SCRIPT" "${ENGINE_COMMON[@]}" \
        --checkpoint "$STAGE/${ARM_C_TAG}.lean.pt" --output "$ARM_C_FLEET" --action "$action" \
        --tag "$ARM_C_TAG" --model-label "$ARM_C_LABEL" \
        --shard-index "$gpu" --shard-count "$TOTAL" >>"$log" 2>&1 || rc=$?
      [ "$rc" -eq 0 ] && break
      echo "lane gpu$gpu action $action attempt $attempt FAILED rc=$rc (see $log)"
    done
    [ "$rc" -eq 0 ] || return 1
    printf 'model=%s\naction=%s\nshard=%s/%s\nlean_sha256=%s\njob_id=%s\ncompleted=%s\n' \
      "$ARM_C_ID" "$action" "$gpu" "$TOTAL" "$LEAN_SHA" "$JOB" "$(date -Is)" >"$MARKERS/${action}.shard${gpu}of${TOTAL}.COMPLETE"
    echo "lane gpu$gpu action $action complete $(date -Is)"
  done
}
pids=()
for gpu in 0 1 2 3; do ( run_lane "$gpu" ) & pids+=("$!"); done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
echo "generation lanes finished after $(( $(date +%s) - T0 ))s lane_failure=$failed"

# ---------------------------------------------------------- 4. verification
# FrameSink only WARNS when ffmpeg fails and the sidecar is written regardless,
# so every pair is checked here; a bad pair is parked so a resubmit redoes it.
rc_verify=0
"$PY" - "$ARM_C_FLEET" "$ARM_C_TAG" "$LEAN_SHA" "$ENGINE_PANEL" <<'PY' || rc_verify=$?
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
fleet, tag, lean_sha, panel_path = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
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
                "model_tag": tag, "seed_pixel_frames": 33}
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
seconds = [json.loads((fleet / f"{tag}_{c}_{a}.mp4.json").read_text())["generation_seconds"]
           for (c, a), why in results if why == "ok"]
print(f"DEC_ARM_C_VERIFY ok={len(results) - len(bad)}/288 bad={len(bad)}"
      + (f" generation_seconds median={sorted(seconds)[len(seconds) // 2]:.1f} max={max(seconds):.1f}" if seconds else ""))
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
  [ "$failed" -eq 0 ] || tail -n 30 "$LOGS"/shard*of${TOTAL}.log >&2 || true
  echo "DEC_ARM_C_INCOMPLETE lane_failure=$failed verify_rc=$rc_verify: resubmit the same command to resume"; exit 1
fi
printf 'videos=288\nlean_sha256=%s\njob_id=%s\ncompleted=%s\n' "$LEAN_SHA" "$JOB" "$(date -Is)" >"$ARM_C_DIR/GENERATION_COMPLETE"
echo "DEC_ARM_C_COMPLETE videos=288 output=$ARM_C_FLEET elapsed=$(( $(date +%s) - T0 ))s"
