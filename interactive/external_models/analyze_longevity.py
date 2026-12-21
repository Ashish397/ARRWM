#!/usr/bin/env python3
"""Small, model-agnostic motion/appearance audit for long world-model videos.

Each input is NAME:PATH:CONTEXT_FRAMES.  The script reports generated duration,
quarter-second optical flow, incremental SIFT scale, and saturation/contrast at
fixed checkpoints.  It deliberately does not turn these into a single quality
score: a static but pretty video and a moving distorted video fail differently.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_video(path: str) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames or fps <= 0:
        raise RuntimeError(f"could not decode {path}")
    return frames, fps


def analyse(name: str, path: str, context_frames: int) -> dict:
    frames, fps = read_video(path)
    generated = frames[context_frames:]
    if not generated:
        raise ValueError(f"{path}: context consumes all {len(frames)} frames")

    sift = cv2.SIFT_create()
    matcher = cv2.BFMatcher()
    stride = max(1, round(fps / 4))
    flow_medians: list[float] = []
    frame_diffs: list[float] = []
    log_scales: list[float] = []
    match_inliers: list[int] = []

    for i in range(0, len(generated) - stride, stride):
        a = cv2.resize(cv2.cvtColor(generated[i], cv2.COLOR_BGR2GRAY), (416, 240))
        b = cv2.resize(
            cv2.cvtColor(generated[i + stride], cv2.COLOR_BGR2GRAY), (416, 240))
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 3, 5, 1.2, 0)
        flow_medians.append(float(np.median(np.linalg.norm(flow, axis=2))))
        frame_diffs.append(float(np.mean(np.abs(a.astype(float) - b.astype(float)))))

        ka, da = sift.detectAndCompute(a, None)
        kb, db = sift.detectAndCompute(b, None)
        if da is None or db is None:
            continue
        good = [pair[0] for pair in matcher.knnMatch(da, db, k=2)
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        if len(good) < 8:
            continue
        src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        matrix, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
        if matrix is not None:
            scale = np.sqrt(matrix[0, 0] ** 2 + matrix[0, 1] ** 2)
            if 0.5 < scale < 2:
                log_scales.append(float(np.log(scale)))
                match_inliers.append(int(mask.sum()) if mask is not None else 0)

    checkpoints = {}
    duration = len(generated) / fps
    for second in (0, 2, 4, 6, 8, 10, 15, 20, 30, 60):
        if second > duration:
            continue
        frame = generated[min(round(second * fps), len(generated) - 1)]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        checkpoints[str(second)] = {
            "saturation_mean": round(float(hsv[:, :, 1].mean()), 3),
            "contrast_std": round(float(gray.std()), 3),
            "sharpness_laplacian": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3),
        }

    return {
        "name": name,
        "path": str(Path(path).resolve()),
        "context_frames": context_frames,
        "fps": fps,
        "generated_frames": len(generated),
        "generated_seconds": round(duration, 3),
        "quarter_second_flow_median_px": round(float(np.median(flow_medians)), 4),
        "quarter_second_absdiff_mean": round(float(np.median(frame_diffs)), 4),
        "incremental_sift_scale_percent": round(
            100 * (float(np.exp(sum(log_scales))) - 1), 3),
        "sift_inliers_median": round(float(np.median(match_inliers)), 3)
        if match_inliers else None,
        "checkpoints": checkpoints,
    }


def parse_spec(value: str) -> tuple[str, str, int]:
    name, path, context = value.split(":", 2)
    return name, path, int(context)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+", type=parse_spec,
                        metavar="NAME:PATH:CONTEXT_FRAMES")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = [analyse(*spec) for spec in args.videos]
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
