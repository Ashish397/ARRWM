#!/usr/bin/env python3
"""Labeller C's files re-chunked with C's measured reaction delay, sent back to C for a review pass.

C did the reaction test after labelling, so their saved chunks have no delay applied. This rewrites chunks_live
from the raw key samples with the delay (full chunk records, as label.html chunkLabels writes them), keeps every
chunk C corrected in review (flag `edited`), and sets reviewed = false so the tool opens each clip as a draft
for C to check and accept. Samples, events, edits and speed ratings are unchanged.
C told us (2026-10-27) they labelled turns while reversing as a steering input (hold left while reversing = left),
whereas the instructions define a turn as the heading's rotation; so on every chunk C labelled as reversing, the
turn label is flipped (flag `yaw_flipped_reversing`).
Writes handout/B_review/labels/ (+ C's reaction test) and handout/B_review.zip.
"""
import json
import math
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from relag import BIT, CHUNK, THR, YAW, axis, mode, relagged

HERE = Path(__file__).resolve().parent
SRC = HERE / "labels_C/labels"
OUT = HERE / "handout/B_review"
REACTION = SRC / "reaction/reaction_20261027-103410.json"
SUMMARY_FROM = SRC / "clip_014.json"  # the one clip saved after the test carries the tool's summary of it


def full_chunks(samples, dur, lag):
    n = round(dur / CHUNK)
    out = [dict(n=0, nx=0, thr=Counter(), yaw=Counter(), ts=0, ys=0, tmin=math.inf, tmax=-math.inf) for _ in range(n)]
    for t0, m, r in samples:
        t = t0 - lag * (r or 1)
        k = math.floor(t / CHUNK + 1e-9)
        if not 0 <= k < n:
            continue
        c, a, b = out[k], axis(m, THR), axis(m, YAW)
        c["n"] += 1; c["nx"] += bool(m & BIT["KeyX"]); c["thr"][a] += 1; c["yaw"][b] += 1; c["ts"] += a; c["ys"] += b
        c["tmin"] = min(c["tmin"], t); c["tmax"] = max(c["tmax"], t)
    res = []
    for k, c in enumerate(out):
        if c["n"] == 0:
            res.append(dict(k=k, throttle=None, yaw=None, n_samples=0, coverage=0)); continue
        unclear = c["nx"] * 2 >= c["n"]
        res.append(dict(k=k, throttle=None if unclear else mode(c["thr"]), yaw=None if unclear else mode(c["yaw"]),
                        unclear=unclear, unclear_frac=round(c["nx"] / c["n"], 3),
                        throttle_keys=mode(c["thr"]), yaw_keys=mode(c["yaw"]),
                        throttle_mean=round(c["ts"] / c["n"], 3), yaw_mean=round(c["ys"] / c["n"], 3),
                        throttle_hist={str(x): v for x, v in c["thr"].items()}, yaw_hist={str(x): v for x, v in c["yaw"].items()},
                        n_samples=c["n"], coverage=round(min(1, (c["tmax"] - c["tmin"] + 1 / 60) / CHUNK), 3)))
    return res


def main():
    rt = json.load(open(SUMMARY_FROM))["reaction_test"]
    lag = (rt["median_press_lag_ms"] + rt["median_release_lag_ms"]) / 2000
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "labels/reaction").mkdir(parents=True)
    shutil.copy2(REACTION, OUT / "labels/reaction" / REACTION.name)
    changed = flipped = 0
    for f in sorted(SRC.glob("clip_*.json")):
        d = json.load(open(f))
        live = full_chunks(d["samples"], d.get("video_duration") or 60, lag)
        chunks = [dict(c) if c.get("edited") else dict(l) for c, l in zip(d["chunks"], live)]
        assert [(c["throttle"], c["yaw"]) for c in chunks] == [(c["throttle"], c["yaw"]) for c in relagged(d, lag)]
        changed += sum((a["throttle"], a["yaw"]) != (b["throttle"], b["yaw"]) for a, b in zip(chunks, d["chunks"]))
        for c in chunks:
            if c["throttle"] is not None and c["throttle"] < 0 and c["yaw"]:
                c["yaw"] = -c["yaw"]; c["yaw_flipped_reversing"] = True
                flipped += 1
        d.update(reviewed=False, reaction_lag_s=lag, reaction_test=rt, chunks_live=live, chunks=chunks,
                 n_chunks_labelled=sum(c["throttle"] is not None for c in chunks),
                 n_chunks_corrected=sum(bool(c.get("edited")) for c in chunks),
                 n_chunks_unclear=sum(bool(c.get("unclear")) for c in chunks))
        json.dump(d, open(OUT / "labels" / f.name, "w"))
    with zipfile.ZipFile(OUT.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((OUT / "labels").rglob("*")):
            z.write(p, p.relative_to(OUT))
    print(f"delay {lag:.3f} s; {len(list(SRC.glob('clip_*.json')))} clips; {changed} chunks changed by the delay; "
          f"{flipped} reversing turn chunks flipped; wrote {OUT.with_suffix('.zip')}")


if __name__ == "__main__":
    main()
