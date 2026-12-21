"""Prepare, finalize, and validate the aligned Frodo8 YUME-5B evaluation.

Generation itself is performed by YUME's released ``sample_5b.py`` under a
four-rank torchrun.  This adapter uses YUME's native image-to-video path with
the common source frame 32 as its single conditioning image, maps the common
controls to YUME's keyboard/mouse vocabulary, and packages that image before
each 480-frame continuation.  It deliberately works one action at a time so
nine independent four-GPU holders can run the nine commands concurrently.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np


UIDS = ("u31", "u04", "a20", "m30", "m38", "m89", "m128", "b36")
ACTIONS = ("F", "FR", "R", "BR", "B", "BL", "L", "FL", "N")
ACTION_SPEC = {
    "F": {"keys": "W", "mouse": "·", "distance": 4, "turn": 0, "rotation": 0},
    "FR": {"keys": "W", "mouse": "→", "distance": 4, "turn": 4, "rotation": 4},
    "R": {"keys": "None", "mouse": "→", "distance": 0, "turn": 4, "rotation": 4},
    "BR": {"keys": "S", "mouse": "→", "distance": 4, "turn": 4, "rotation": 4},
    "B": {"keys": "S", "mouse": "·", "distance": 4, "turn": 0, "rotation": 0},
    "BL": {"keys": "S", "mouse": "←", "distance": 4, "turn": 4, "rotation": 4},
    "L": {"keys": "None", "mouse": "←", "distance": 0, "turn": 4, "rotation": 4},
    "FL": {"keys": "W", "mouse": "←", "distance": 4, "turn": 4, "rotation": 4},
    "N": {"keys": "None", "mouse": "·", "distance": 0, "turn": 0, "rotation": 0},
}
FPS = 16
CONTEXT_FRAMES = 1
GENERATED_FRAMES = 480
# The released sampler calls these 32-frame chunks, but the causal VAE overlap
# yields 29 newly exported frames per segment.  Seventeen segments therefore
# provide 493 frames, from which we take the first 480 (exactly 30 seconds).
ROLLOUT_SEGMENTS = 17
FINAL_SEGMENT_INDEX = ROLLOUT_SEGMENTS - 1
TOTAL_FRAMES = CONTEXT_FRAMES + GENERATED_FRAMES
BASE_SEED = 43
SCENE_PROMPT = (
    "A first-person view from a small delivery robot travelling along a "
    "street or sidewalk in a real outdoor environment."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cached_sha256(path: Path, cache_root: Path) -> str:
    """Hash large public weights once even when nine holders start together."""
    stat = path.stat()
    key = hashlib.sha256(
        f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
    ).hexdigest()
    cache_root.mkdir(parents=True, exist_ok=True)
    cache = cache_root / f"{key}.sha256"
    lock = cache_root / f"{key}.lock"
    with lock.open("w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if not cache.exists():
            temporary = cache.with_suffix(f".tmp.{os.getpid()}")
            temporary.write_text(sha256(path) + "\n")
            temporary.replace(cache)
        value = cache.read_text().strip()
    if len(value) != 64:
        raise RuntimeError(f"bad cached SHA-256 for {path}: {value!r}")
    return value


def probe(path: Path) -> dict[str, Any]:
    data = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries",
                "stream=nb_read_frames,r_frame_rate,width,height,pix_fmt:format_tags",
                "-of", "json", str(path),
            ],
            text=True,
        )
    )
    if not data.get("streams"):
        raise RuntimeError(f"no video stream: {path}")
    stream = data["streams"][0]
    numerator, denominator = map(int, stream["r_frame_rate"].split("/"))
    return {
        "frames": int(stream["nb_read_frames"]),
        "fps": numerator / denominator,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "pix_fmt": stream.get("pix_fmt"),
        "tags": data.get("format", {}).get("tags", {}),
    }


def read_rgb(path: Path, frame: int, width: int, height: int, scale: bool) -> np.ndarray:
    filters = []
    if scale:
        filters.append(f"scale={width}:{height}:flags=bicubic")
    filters.append(f"select=eq(n\\,{frame})")
    payload = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-threads", "1", "-i", str(path),
            "-vf", ",".join(filters), "-frames:v", "1", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-",
        ]
    )
    expected = width * height * 3
    if len(payload) != expected:
        raise RuntimeError((path, frame, len(payload), expected))
    return np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def stable_path(args: argparse.Namespace, uid: str) -> Path:
    return args.output / f"yume5b_{uid}_{args.action}.mp4"


def source_path(args: argparse.Namespace, uid: str) -> Path:
    return args.seed_dir / f"seed65_{uid}_f0.png"


def uid_seed(uid: str) -> int:
    offset = int.from_bytes(hashlib.sha256(uid.encode("utf-8")).digest()[:4], "big")
    return (BASE_SEED + offset) % (2**31 - 1)


def validate_source(path: Path) -> dict[str, Any]:
    payload = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(path),
        ],
        text=True,
    )
    streams = json.loads(payload).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"canonical image must have one image stream: {path}")
    width = int(streams[0]["width"])
    height = int(streams[0]["height"])
    if width <= 0 or height <= 0:
        raise RuntimeError(f"invalid canonical image dimensions: {path} {width}x{height}")
    return {"width": width, "height": height}


def validate_stable(args: argparse.Namespace, uid: str) -> tuple[bool, str]:
    video = stable_path(args, uid)
    sidecar = Path(str(video) + ".json")
    if not video.exists() or not sidecar.exists():
        return False, "missing video or sidecar"
    try:
        info = probe(video)
        meta = json.loads(sidecar.read_text())
        expected = {
            "model": "YUME-5B-720P",
            "eval_model_key": "yume5b",
            "source_dataset": "FrodoBots",
            "uid": uid,
            "action": args.action,
            "context_frames": CONTEXT_FRAMES,
            "generated_frames": GENERATED_FRAMES,
            "generation_boundary_real_frame": 32,
            "generation_start_video_frame": CONTEXT_FRAMES,
            "fps": FPS,
            "rollout_segments": ROLLOUT_SEGMENTS,
        }
        for key, value in expected.items():
            if meta.get(key) != value:
                return False, f"sidecar {key}={meta.get(key)!r}, expected {value!r}"
        if info["frames"] != TOTAL_FRAMES or not math.isclose(info["fps"], FPS):
            return False, f"media frames/fps {info['frames']}/{info['fps']}"
        source = source_path(args, uid)
        if meta.get("context_source_sha256") != sha256(source):
            return False, "context source hash mismatch"
        if meta.get("stable_video_sha256") != sha256(video):
            return False, "stable video hash mismatch"
        comment = info["tags"].get("comment", "")
        if "generation_boundary_real_frame=32" not in comment:
            return False, "missing embedded boundary metadata"
        reference = read_rgb(source, 0, info["width"], info["height"], scale=True)
        packaged = read_rgb(video, 0, info["width"], info["height"], scale=False)
        mae = float(np.abs(reference.astype(np.int16) - packaged.astype(np.int16)).mean())
        if mae > 8.0:
            return False, f"frame-32 alignment MAE {mae:.4f}"
        # Decode both ends of the generated interval; visual/model collapse is
        # not rejected here, but corrupt or truncated media is.
        read_rgb(video, CONTEXT_FRAMES, info["width"], info["height"], scale=False)
        read_rgb(video, TOTAL_FRAMES - 1, info["width"], info["height"], scale=False)
    except Exception as exc:  # validation reports all malformed partials
        return False, str(exc)
    return True, "ok"


def provenance(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint = args.model_dir
    required = {
        "diffusion_model": checkpoint / "diffusion_pytorch_model.safetensors",
        "vae": checkpoint / "Wan2.2_VAE.pth",
        "text_encoder": checkpoint / "models_t5_umt5-xxl-enc-bf16.pth",
        "model_config": checkpoint / "config.json",
        "inference_code": args.yume_root / "fastvideo/sample/sample_5b.py",
        "video_reader_fallback": args.yume_root / "fastvideo/utils/video_reader.py",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing YUME-5B release assets: " + ", ".join(missing))
    hashes = {
        name: {"path": str(path.resolve()), "sha256": cached_sha256(path, args.stage / "hashes")}
        for name, path in required.items()
    }
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(args.yume_root), "rev-parse", "HEAD"], text=True
        ).strip()
    except subprocess.CalledProcessError:
        commit = "unknown"
    return {"official_repository_commit": commit, "artifacts": hashes}


def archive_invalid(args: argparse.Namespace, uid: str, reason: str) -> None:
    video = stable_path(args, uid)
    sidecar = Path(str(video) + ".json")
    archive = args.stage / "archive_invalid" / f"{int(time.time())}_{args.action}_{uid}"
    archive.mkdir(parents=True, exist_ok=True)
    for path in (video, sidecar):
        if path.exists() or path.is_symlink():
            shutil.move(str(path), str(archive / path.name))
    (archive / "reason.txt").write_text(reason + "\n")


def prepare(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    for uid in UIDS:
        validate_source(source_path(args, uid))

    pending = []
    for uid in UIDS:
        ok, reason = validate_stable(args, uid)
        if ok:
            continue
        video = stable_path(args, uid)
        sidecar = Path(str(video) + ".json")
        if video.exists() or sidecar.exists() or video.is_symlink():
            archive_invalid(args, uid, reason)
        pending.append(uid)

    action_root = args.stage / "inputs" / args.action
    vendor = args.stage / "vendor" / args.action
    if action_root.exists():
        shutil.rmtree(action_root)
    if vendor.exists():
        shutil.rmtree(vendor)
    action_root.mkdir(parents=True)
    vendor.mkdir(parents=True)

    work_items = list(pending)
    if work_items:
        padded_count = int(math.ceil(len(work_items) / 4.0) * 4)
        for index in range(len(work_items), padded_count):
            work_items.append(f"pad{index - len(pending):02d}_{pending[index % len(pending)]}")

    spec = ACTION_SPEC[args.action]
    for index, item in enumerate(work_items):
        uid = item.split("_")[-1] if item.startswith("pad") else item
        link = action_root / f"{item}.png"
        link.symlink_to(source_path(args, uid).resolve())

    payload = {
        "status": "complete" if not pending else "pending",
        "model": "YUME-5B-720P",
        "eval_model_key": "yume5b",
        "source_dataset": "FrodoBots",
        "action": args.action,
        "action_spec": spec,
        "uids": list(UIDS),
        "pending_uids": pending,
        "work_items": work_items,
        "input_root": str(action_root.resolve()),
        "vendor_output": str(vendor.resolve()),
        "output_root": str(args.output.resolve()),
        "context_frames": CONTEXT_FRAMES,
        "context_mode": "official native single-image conditioning",
        "context_source_frames": [32, 32],
        "generation_boundary_real_frame": 32,
        "generated_frames": GENERATED_FRAMES,
        "fps": FPS,
        "rollout_segments": ROLLOUT_SEGMENTS,
        "base_seed": BASE_SEED,
        "uid_seeds": {uid: uid_seed(uid) for uid in UIDS},
        "scene_prompt": SCENE_PROMPT,
        "provenance": provenance(args),
    }
    atomic_json(args.stage / f"manifest_{args.action}.json", payload)
    print(json.dumps({k: v for k, v in payload.items() if k != "provenance"}, indent=2))


def package_video(source: Path, generated: Path, destination: Path) -> None:
    generated_info = probe(generated)
    if generated_info["frames"] < GENERATED_FRAMES or not math.isclose(
        generated_info["fps"], FPS
    ):
        raise RuntimeError(f"bad generated media: {generated} {generated_info}")
    width, height = generated_info["width"], generated_info["height"]
    temporary = destination.with_suffix(f".tmp.{os.getpid()}.mp4")
    comment = (
        "YUME-5B FrodoBots evaluation; context=source_frame_32; "
        "generation_boundary_real_frame=32; generation_start_video_frame=1; "
        "generated_frames=480; fps=16"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-threads", "4",
            "-loop", "1", "-framerate", "16", "-i", str(source),
            "-i", str(generated), "-filter_complex",
            (
                "[0:v]trim=start_frame=0:end_frame=1,"
                f"setpts=PTS-STARTPTS,scale={width}:{height}:flags=bicubic,"
                "fps=16,setsar=1,format=yuv420p[ctx];"
                f"[1:v]trim=start_frame=0:end_frame={GENERATED_FRAMES},"
                "setpts=PTS-STARTPTS,fps=16,setsar=1,format=yuv420p[gen];"
                "[ctx][gen]concat=n=2:v=1:a=0[out]"
            ),
            "-map", "[out]", "-frames:v", str(TOTAL_FRAMES), "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p", "-r", "16",
            "-movflags", "+faststart", "-metadata", "title=YUME-5B Frodo8 aligned rollout",
            "-metadata", f"comment={comment}", str(temporary),
        ],
        check=True,
    )
    temporary.replace(destination)


def finalize(args: argparse.Namespace) -> None:
    manifest_path = args.stage / f"manifest_{args.action}.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["action"] != args.action:
        raise RuntimeError(f"wrong manifest action in {manifest_path}")
    vendor = Path(manifest["vendor_output"])
    spec = ACTION_SPEC[args.action]
    for uid in manifest["pending_uids"]:
        candidates = sorted(vendor.glob(f"{uid}_*_{FINAL_SEGMENT_INDEX}.mp4"))
        if len(candidates) != 1:
            raise RuntimeError(f"expected one final vendor video for {uid}: {candidates}")
        generated = candidates[0]
        destination = stable_path(args, uid)
        package_video(source_path(args, uid), generated, destination)
        meta = {
            "model": "YUME-5B-720P",
            "eval_model_key": "yume5b",
            "source_dataset": "FrodoBots",
            "uid": uid,
            "action": args.action,
            "yume_keyboard": spec["keys"],
            "yume_mouse_yaw": spec["mouse"],
            "yume_distance": spec["distance"],
            "yume_turn": spec["turn"],
            "yume_rotation": spec["rotation"],
            "context_mode": "official native single-image conditioning",
            "context_source": str(source_path(args, uid).resolve()),
            "context_source_sha256": sha256(source_path(args, uid)),
            "context_source_frames": [32, 32],
            "context_frames": CONTEXT_FRAMES,
            "generation_boundary_real_frame": 32,
            "generation_start_video_frame": CONTEXT_FRAMES,
            "generated_frames": GENERATED_FRAMES,
            "generated_seconds": GENERATED_FRAMES / FPS,
            "total_frames": TOTAL_FRAMES,
            "fps": FPS,
            "rollout_segments": ROLLOUT_SEGMENTS,
            "base_seed": BASE_SEED,
            "uid_seed": uid_seed(uid),
            "seed_rule": "base + first32bits(sha256(uid)), modulo 2^31-1; matched across actions",
            "scene_prompt": SCENE_PROMPT,
            "vendor_output": str(generated.resolve()),
            "vendor_output_sha256": sha256(generated),
            "stable_video_sha256": sha256(destination),
            "packaging": "1 conditioning frame + 480 generated frames; libx264 CRF 12",
            "provenance": manifest["provenance"],
        }
        atomic_json(Path(str(destination) + ".json"), meta)
        ok, reason = validate_stable(args, uid)
        if not ok:
            raise RuntimeError(f"post-package validation failed for {uid}: {reason}")
        print(f"YUME_PACKAGED uid={uid} action={args.action} frames={TOTAL_FRAMES}")


def validate_action(args: argparse.Namespace, require_complete: bool = True) -> bool:
    rows = []
    passed = True
    for uid in UIDS:
        ok, reason = validate_stable(args, uid)
        rows.append({"uid": uid, "ok": ok, "reason": reason})
        passed &= ok
    report = {
        "status": "pass" if passed else "incomplete",
        "action": args.action,
        "expected": len(UIDS),
        "valid": sum(row["ok"] for row in rows),
        "rows": rows,
    }
    atomic_json(args.stage / f"validation_{args.action}.json", report)
    print(json.dumps(report, indent=2))
    if require_complete and not passed:
        raise SystemExit(1)
    return passed


def parse_args() -> argparse.Namespace:
    repo = Path(os.environ.get("AF_ROOT", Path(__file__).resolve().parents[2]))
    remote_root = Path(
        os.environ.get(
            "ARRWM_REMOTE_ROOT",
            "/lus/lfs1aip2/scratch/u6qf/as1748.u6qf/ARRWM_straggler",
        )
    )
    aligned = Path(os.environ.get("ALIGNED32_STAGE", remote_root / "aligned32_stage"))
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "complete", "finalize", "validate"))
    parser.add_argument("--action", required=True, choices=ACTIONS)
    parser.add_argument("--repo-root", type=Path, default=repo)
    parser.add_argument(
        "--yume-root", type=Path,
        default=Path(os.environ.get("YUME_ROOT", repo / "third_party/YUME")),
    )
    parser.add_argument(
        "--model-dir", type=Path,
        default=Path(
            os.environ.get("YUME_MODEL_DIR", remote_root / "yume/Yume-5B-720P")
        ),
    )
    parser.add_argument(
        "--seed-dir", type=Path,
        default=Path(os.environ.get("YUME_SEED_DIR", aligned / "seed_frame32")),
    )
    parser.add_argument(
        "--stage", type=Path,
        default=Path(os.environ.get("YUME_FRODO_STAGE", aligned / "yume5b_frodo8")),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(os.environ.get("YUME_OUT", aligned / "fleet30s_aligned32/yume5b")),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.stage.mkdir(parents=True, exist_ok=True)
    if args.command == "prepare":
        prepare(args)
    elif args.command == "complete":
        raise SystemExit(0 if validate_action(args, require_complete=False) else 1)
    elif args.command == "finalize":
        finalize(args)
    else:
        validate_action(args)


if __name__ == "__main__":
    main()
