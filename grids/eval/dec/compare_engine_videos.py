#!/usr/bin/env python3
"""Self-check for the ENGINE path: compare a regenerated "Ours" panel video with
the published one (``interactive/external_models/ours_panel32.py`` sidecars).

Sidecar fingerprint: every field that defines the sample must be equal --
checkpoint SHA, bundle SHA, panel manifest SHA, source stream / boundary SHA,
prompt SHA, sampling seed and rule, action vector, denoising steps, CARN commit
flag, frame layout.  Paths, labels and timings are ignored.

Pixels: max absolute difference and PSNR for the seed frames (0-32), the first
generated chunk (33-44), the first two seconds and all generated frames, plus
PSNR per second.  PASS = fingerprint equal AND first generated chunk at or
above ``--min-early-psnr`` dB.  Bit-exactness (identical file hash or identical
decoded pixels) is reported, not required: GPU kernels are not deterministic
and a 30 s autoregressive rollout amplifies rounding differences.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_videos import read_frames, span_stats  # noqa: E402  (same directory)

FINGERPRINT_KEYS = (
    "schema_version", "context_id", "dataset", "action", "throttle", "steer", "physical_noop",
    "panel_id", "panel_manifest_sha256", "source_stream_sha256",
    "source_boundary_normalized_rgb24_sha256", "bundle_sha256",
    "seed_pixel_frames", "seed_latent_frames", "seed_action_spans_half_open",
    "generation_boundary_canonical_frame", "first_generated_output_frame",
    "generated_frames", "total_frames", "fps", "prompt", "prompt_sha256",
    "checkpoint_sha256", "sampling_seed", "sampling_seed_rule",
    "denoising_steps", "carn_commit",
)
# Same as above without the checkpoint: "differs from the published row only in
# the checkpoint" (used by prepare_engine_candidates_eval.py).
SETTINGS_KEYS = tuple(key for key in FINGERPRINT_KEYS if key != "checkpoint_sha256")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sidecar_differences(new: dict, old: dict, keys=FINGERPRINT_KEYS) -> dict:
    return {key: {"new": new.get(key), "published": old.get(key)}
            for key in keys if new.get(key) != old.get(key)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--published", type=Path, required=True)
    parser.add_argument("--context-frames", type=int, default=33)
    parser.add_argument("--min-early-psnr", type=float, default=30.0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    failures: list[str] = []
    result: dict = {"new": str(args.new), "published": str(args.published)}
    side_new, side_old = Path(str(args.new) + ".json"), Path(str(args.published) + ".json")
    if side_new.is_file() and side_old.is_file():
        a, b = json.loads(side_new.read_text()), json.loads(side_old.read_text())
        missing = [key for key in FINGERPRINT_KEYS if key not in b]
        if missing:
            failures.append(f"published sidecar lacks fingerprint keys {missing}")
        differences = sidecar_differences(a, b)
        result["sidecar_differences"] = differences
        result["sidecar_fingerprint_equal"] = not differences and not missing
        result["generation_seconds"] = {"new": a.get("generation_seconds"),
                                        "published": b.get("generation_seconds")}
        if differences:
            failures.append(f"sidecar fields differ: {sorted(differences)}")
    else:
        failures.append("missing sidecar for one of the videos")

    result["file_sha256_equal"] = file_sha256(args.new) == file_sha256(args.published)
    new, old = read_frames(args.new), read_frames(args.published)
    result["new_shape"], result["published_shape"] = list(new.shape), list(old.shape)
    if new.shape != old.shape:
        failures.append(f"shape mismatch {new.shape} vs {old.shape}")
    else:
        c = args.context_frames
        result["seed_frames"] = span_stats(new[:c], old[:c])
        result["first_chunk"] = span_stats(new[c:c + 12], old[c:c + 12])
        result["first_2s"] = span_stats(new[c:c + 32], old[c:c + 32])
        result["generated_all"] = span_stats(new[c:], old[c:])
        result["psnr_db_per_second"] = [
            round(span_stats(new[s:s + 16], old[s:s + 16])["psnr_db"], 2)
            for s in range(c, new.shape[0], 16)]
        result["decoded_pixels_identical"] = bool(np.array_equal(new, old))
        if result["first_chunk"]["psnr_db"] < args.min_early_psnr:
            failures.append(f"first generated chunk PSNR {result['first_chunk']['psnr_db']:.2f} dB "
                            f"< {args.min_early_psnr}")
    result["failures"] = failures
    result["status"] = "pass" if not failures else "fail"
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n")
    print(text)
    raise SystemExit(0 if not failures else 1)


if __name__ == "__main__":
    main()
