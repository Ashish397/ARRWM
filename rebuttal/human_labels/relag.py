#!/usr/bin/env python3
"""Recompute a label file's chunks with a different reaction delay (Python port of label.html chunkLabels).

Labeller C did the reaction test after labelling, so 22 of their 23 clips were saved with reaction_lag_s = 0.
Live chunks are recomputed from the raw key samples with the measured delay; chunks the labeller corrected in
review (flag `edited`) keep the corrected value, since corrections were made by eye against the replayed video.
"""
import json
import math
from collections import Counter

CHUNK = 0.6
BIT = {'KeyW': 1, 'KeyA': 2, 'KeyS': 4, 'KeyD': 8, 'ArrowUp': 16, 'ArrowDown': 32, 'ArrowLeft': 64, 'ArrowRight': 128,
       'KeyX': 256, 'KeyI': 512, 'KeyJ': 1024, 'KeyK': 2048, 'KeyL': 4096}
THR = [("KeyI", "KeyK", 3), ("ArrowUp", "ArrowDown", 2), ("KeyW", "KeyS", 1)]
YAW = [("KeyJ", "KeyL", 3), ("ArrowLeft", "ArrowRight", 2), ("KeyA", "KeyD", 1)]


def axis(m, levels):
    for p, n, val in levels:
        b = (1 if m & BIT[p] else 0) - (1 if m & BIT[n] else 0)
        if b:
            return val * b
    return 0


def mode(h):
    best, bn = None, -1
    for x, cnt in h.items():
        if cnt > bn or (cnt == bn and abs(x) > abs(best)):
            best, bn = x, cnt
    return best


def chunk_labels(samples, dur, lag):
    n = round(dur / CHUNK)
    out = [dict(n=0, nx=0, thr=Counter(), yaw=Counter()) for _ in range(n)]
    for t0, m, r in samples:
        k = math.floor((t0 - lag * (r or 1)) / CHUNK + 1e-9)
        if 0 <= k < n:
            c = out[k]; c["n"] += 1; c["nx"] += bool(m & BIT["KeyX"]); c["thr"][axis(m, THR)] += 1; c["yaw"][axis(m, YAW)] += 1
    res = []
    for k, c in enumerate(out):
        if c["n"] == 0:
            res.append(dict(k=k, throttle=None, yaw=None)); continue
        unclear = c["nx"] * 2 >= c["n"]
        res.append(dict(k=k, throttle=None if unclear else mode(c["thr"]), yaw=None if unclear else mode(c["yaw"])))
    return res


def relagged(d, lag):
    """Chunks of label file d recomputed with reaction delay lag (s); review-corrected chunks keep their value."""
    live = chunk_labels(d["samples"], d.get("video_duration") or 60, lag)
    return [dict(c) if c.get("edited") else {**c, "throttle": l["throttle"], "yaw": l["yaw"]}
            for c, l in zip(d["chunks"], live)]
