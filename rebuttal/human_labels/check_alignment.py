#!/usr/bin/env python3
"""Pixel check of the clip <-> motion.npy alignment (CPU, ~1 s per clip).

For each clip, mean absolute frame difference (128x72 grey) is averaged over 11-frame windows
starting at clip frame 12j+o and correlated with the mean |CoTracker displacement| of motion
chunk start_chunk+j, for frame offsets o in [-6, 18]. A correctly aligned clip peaks at o = 0.
Writes meta/alignment_check.json.
"""
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MOTION = Path.home() / "frodobots/frodobots_motion"
OFFS = range(-6, 19)


def scan(mp4, mo):
    b = subprocess.run(["nice", "-n", "15", "ffmpeg", "-v", "error", "-i", str(mp4), "-vf", "scale=128:72,format=gray",
                        "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    f = np.frombuffer(b, np.uint8).reshape(-1, 72, 128).astype(np.float32)
    d = np.abs(np.diff(f, axis=0)).mean((1, 2))
    mag = np.nan_to_num(np.linalg.norm(mo[:, :, :2], axis=-1)).mean(1)
    r = {}
    for o in OFFS:
        ks = [k for k in range(len(mag)) if 12 * k + o >= 0 and 12 * k + o + 11 <= len(d)]
        dc = np.array([d[12 * k + o:12 * k + o + 11].mean() for k in ks])
        r[o] = float(np.corrcoef(dc, mag[ks])[0, 1])
    return r


def main():
    rows = list(csv.DictReader(open(HERE / "clips/manifest.csv")))
    out = {}
    for r in rows:
        k0, n = int(r["start_chunk"]), int(r["n_chunks"])
        mo = np.load(MOTION / r["part"] / r["ride"] / "motion.npy")[k0:k0 + n]
        s = scan(HERE / "clips" / f"{r['clip']}.mp4", mo)
        best = max(s, key=s.get)
        out[r["clip"]] = dict(ride=r["ride"], best_offset_frames=best, r_best=round(s[best], 3),
                              r_at_0=round(s[0], 3))
        print(r["clip"], r["ride"], "best offset", best, "r", round(s[best], 3), "r@0", round(s[0], 3), flush=True)
    offs = np.array([v["best_offset_frames"] for v in out.values()])
    summ = dict(n=len(offs), median_best_offset=float(np.median(offs)),
                frac_within_2_frames=float(np.mean(np.abs(offs) <= 2)))
    print(summ)
    (HERE / "meta/alignment_check.json").write_text(json.dumps(dict(summary=summ, clips=out), indent=1))


if __name__ == "__main__":
    main()
