#!/usr/bin/env python3
"""Compare a regenerated panel video with its archived counterpart.

Reports, for context frames (0-32), the first generated chunk (33-44), the
first two seconds and the whole generated span: max absolute pixel difference
and PSNR.  Also compares the two sidecars' contract fingerprint (same
checkpoint, config, runner, bundle, seed, rungs) and the pre-encode RGB hash
(bit-exact generation).  Exit 0 = pass, 1 = fail.

Pass rule: the contract fingerprints are equal AND the first generated chunk
reaches ``--min-early-psnr`` dB.  A bit-identical rerun is reported but not
required: GPU kernels are not guaranteed deterministic and tiny differences are
amplified chaotically over a 30 s autoregressive rollout.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def read_frames(path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise SystemExit(f"cannot open {path}")
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise SystemExit(f"no frames decoded from {path}")
    return np.stack(frames)


def span_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = a.astype(np.int16) - b.astype(np.int16)
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    return {
        "frames": int(a.shape[0]),
        "max_abs_diff": int(np.abs(diff).max()),
        "mean_abs_diff": float(np.abs(diff).mean()),
        "psnr_db": float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--archived", type=Path, required=True)
    parser.add_argument("--context-frames", type=int, default=33)
    parser.add_argument("--min-early-psnr", type=float, default=30.0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    new = read_frames(args.new)
    old = read_frames(args.archived)
    result: dict = {"new": str(args.new), "archived": str(args.archived),
                    "new_shape": list(new.shape), "archived_shape": list(old.shape)}
    failures = []
    if new.shape != old.shape:
        failures.append(f"shape mismatch {new.shape} vs {old.shape}")
    else:
        c = args.context_frames
        result["context"] = span_stats(new[:c], old[:c])
        result["first_chunk"] = span_stats(new[c:c + 12], old[c:c + 12])
        result["first_2s"] = span_stats(new[c:c + 32], old[c:c + 32])
        result["generated_all"] = span_stats(new[c:], old[c:])
        per_second = []
        for start in range(c, new.shape[0], 16):
            per_second.append(round(span_stats(new[start:start + 16], old[start:start + 16])["psnr_db"], 2))
        result["psnr_db_per_second"] = per_second
        if result["first_chunk"]["psnr_db"] < args.min_early_psnr:
            failures.append(
                f"first generated chunk PSNR {result['first_chunk']['psnr_db']:.2f} dB "
                f"< {args.min_early_psnr}")
        # Context frames are reported only: with a non-bit-exact rerun, x264
        # lookahead lets later generated frames perturb their encoding slightly.

    side_new = Path(str(args.new) + ".json")
    side_old = Path(str(args.archived) + ".json")
    if side_new.is_file() and side_old.is_file():
        a = json.loads(side_new.read_text())
        b = json.loads(side_old.read_text())
        keys = ("contract_fingerprint", "checkpoint_sha256", "teacher_checkpoint_sha256",
                "config_sha256", "runner_sha256", "bundle_sha256", "bundle_index_sha256",
                "sampling_seed", "denoising_rungs", "generated_rgb24_sha256",
                "decoded_seed_rgb24_sha256", "output_sha256")
        result["sidecar"] = {key: {"new": a.get(key), "archived": b.get(key),
                                   "equal": a.get(key) == b.get(key)} for key in keys}
        result["bit_exact_generation"] = bool(result["sidecar"]["generated_rgb24_sha256"]["equal"])
        result["generation_seconds"] = {"new": a.get("generation_seconds"),
                                        "archived": b.get("generation_seconds")}
        for key in ("contract_fingerprint", "checkpoint_sha256", "runner_sha256",
                    "config_sha256", "sampling_seed"):
            if not result["sidecar"][key]["equal"]:
                failures.append(f"sidecar {key} differs")
    else:
        failures.append("missing sidecar for one of the videos")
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
