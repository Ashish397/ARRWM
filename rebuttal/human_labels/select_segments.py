#!/usr/bin/env python3
"""Stage 1 of the human-label set: rank candidate 60 s segments from the local sensor summaries.

Uses only existing data (no video): analysis/data/sensors/*.npz on the motion-chunk grid via
analysis/timebase.py (elapsed video time), cam_gaps.json, motion.npy lengths, and the ride GPS
CSVs + playlists copied to meta/. Writes meta/candidates.json (oversampled, ranked, at most one
segment per ride) for the face filter + fetch stage (prepare_clips.py).

Segment = 100 motion chunks (60 s): video seconds [(1+12*k0)/20, (1+12*(k0+100))/20).
Rules: start >= 10 s, end <= ride end - 10 s, all chunks inside motion.npy, no camera
timestamp gap before the segment end, no #EXT-X-DISCONTINUITY in the ride's playlist.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ANA = HERE.parent / "analysis"
sys.path.insert(0, str(ANA))
from timebase import time_windows  # noqa: E402

MOTION = Path.home() / "frodobots/frodobots_motion"
META = HERE / "meta"
SEG = 100                      # chunks per segment (60 s)
STEP = 5                       # candidate start stride in chunks (3 s)
N_CAND = 240                   # oversample ~4x for the face filter (prepare_clips.py takes them in rank order)
TURN_SIGN = -1.0               # wheel differential sign that matches the angular command (pca_vs_sensors_results.json)

CITY = {(-32.0, 116.0): "Perth", (-41.5, 175.0): "Wellington", (-41.0, 175.0): "Wellington",
        (59.5, 18.0): "Stockholm", (40.5, -3.5): "Madrid", (40.5, -4.0): "Madrid",
        (42.0, 12.5): "Rome", (-37.0, 174.5): "Auckland", (-37.0, 175.0): "Auckland"}
# final per-city clip counts (sum 60; Auckland/Rome have few rides); candidates get 4x these
FINAL_QUOTA = {"Perth": 15, "Wellington": 13, "Madrid": 12, "Stockholm": 9, "Rome": 6, "Auckland": 5}
CITY_QUOTA = {k: 4 * v for k, v in FINAL_QUOTA.items()}
EXTRA_MULT = 8                 # --extend: further candidates per city, x FINAL_QUOTA

CATS = ("reverse", "spin_l", "spin_r", "turn_l", "turn_r", "drive_turn_l", "drive_turn_r",
        "stop", "fwd_slow", "fwd_mid", "fwd_fast")
# desired chunk totals per category (sized for the 6000-chunk final set); gain has diminishing returns
TARGET = {"reverse": 800, "spin_l": 300, "spin_r": 300, "turn_l": 500, "turn_r": 500,
          "drive_turn_l": 400, "drive_turn_r": 400, "stop": 900, "fwd_slow": 700,
          "fwd_mid": 900, "fwd_fast": 700}


def chunk_cats(fwd, turn):
    a = np.abs(turn)
    c = {
        "reverse": fwd < -20,
        "spin_l": (np.abs(fwd) < 15) & (turn > 30),
        "spin_r": (np.abs(fwd) < 15) & (turn < -30),
        "turn_l": turn > 20,
        "turn_r": turn < -20,
        "drive_turn_l": (fwd > 20) & (turn > 20),
        "drive_turn_r": (fwd > 20) & (turn < -20),
        "stop": (np.abs(fwd) < 2) & (a < 2),
        "fwd_slow": (fwd > 20) & (fwd <= 50) & (a < 15),
        "fwd_mid": (fwd > 50) & (fwd <= 90) & (a < 15),
        "fwd_fast": (fwd > 90) & (a < 15),
    }
    return np.stack([c[k] for k in CATS], 1).astype(np.int32)


def ride_gps(part, ride):
    rid = ride.split("_")[1]
    p = META / part / ride / f"gps_data_{rid}.csv"
    try:
        a = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2)
        a = a[(np.abs(a[:, 0]) > 1e-6) & (np.abs(a[:, 1]) > 1e-6)]
        return float(np.median(a[:, 0])), float(np.median(a[:, 1]))
    except Exception:
        return np.nan, np.nan


def has_discontinuity(part, ride):
    for p in (META / part / ride / "recordings").glob("*uid_s_1000*video*.m3u8"):
        return "DISCONTINUITY" in p.read_text()
    return True


def main():
    gaps = json.loads((ANA / "data/cam_gaps.json").read_text())
    rows = []
    for p in sorted((ANA / "data/sensors").glob("*.npz")):
        part, ride = p.stem.split("__")
        mp = MOTION / part / ride / "motion.npy"
        if not mp.exists() or has_discontinuity(part, ride):
            continue
        n_mo = len(np.load(mp, mmap_mode="r"))
        z = np.load(p)
        dur = len(z["bin_linear"]) * 0.1
        w = time_windows(z, n_mo)
        fwd = w["rpm"].mean(1)
        turn = TURN_SIGN * 0.5 * ((w["rpm"][:, 0] + w["rpm"][:, 2]) - (w["rpm"][:, 1] + w["rpm"][:, 3]))
        ok = np.isfinite(fwd) & np.isfinite(w["linear"])
        # first gap time (s from first frame) via chunk-start rows 1+12k -> win_lo
        g = gaps.get(f"{part}/{ride}", [])
        t_gap = np.inf
        if g:
            rows_k = 1 + 12 * np.arange(len(z["win_lo"]))
            t_gap = float(np.interp(min(r for r, _ in g), rows_k, z["win_lo"] - z["bin_t0"]))
        la, lo = ride_gps(part, ride)
        key = (round(la * 2) / 2, round(lo * 2) / 2) if np.isfinite(la) else None
        city = CITY.get(key)
        if city is None:
            continue
        C = chunk_cats(np.nan_to_num(fwd), np.nan_to_num(turn)) * ok[:, None]
        for k0 in range(17, n_mo - SEG + 1, STEP):           # (1+12*17)/20 = 10.25 s
            t0, t1 = (1 + 12 * k0) / 20, (1 + 12 * (k0 + SEG)) / 20
            if t1 > dur - 10 or t1 > t_gap - 1 or not ok[k0:k0 + SEG].all():
                continue
            cnt = C[k0:k0 + SEG].sum(0)
            rows.append(dict(part=part, ride=ride, city=city, lat=la, lon=lo, k0=int(k0),
                             t0=t0, t1=t1, n_motion=int(n_mo), dur=round(dur, 1),
                             counts={c: int(v) for c, v in zip(CATS, cnt)}))
    print(f"candidate windows: {len(rows)} from {len(set(r['ride'] for r in rows))} rides")

    # greedy set selection over all (ride, start) windows: diminishing-return coverage of
    # TARGET, city quotas, at most one window per ride
    tgt = np.array([TARGET[c] for c in CATS], float)
    V = np.array([[r["counts"][c] for c in CATS] for r in rows], float)
    city = np.array([r["city"] for r in rows]); rid = np.array([r["ride"] for r in rows])
    alive = np.ones(len(rows), bool)
    tot = np.zeros(len(CATS)); quota = dict(CITY_QUOTA); chosen = []
    n_cand, n_quota = N_CAND, sum(CITY_QUOTA.values())
    if "--extend" in sys.argv:
        # keep the existing ranked list (already partly processed) and append more candidates,
        # EXTRA_MULT x FINAL_QUOTA per city, continuing the same greedy from its state
        key = {(r["ride"], r["k0"]): i for i, r in enumerate(rows)}
        for r in json.loads((META / "candidates.json").read_text()):
            i = key[(r["ride"], r["k0"])]
            chosen.append(i); tot += V[i]; quota[city[i]] -= 1; alive &= rid != rid[i]
        for k, v in FINAL_QUOTA.items():
            quota[k] = max(quota[k], 0) + EXTRA_MULT * v
        n_quota = len(chosen) + EXTRA_MULT * sum(FINAL_QUOTA.values())
        n_cand = n_quota
    util = lambda t: np.sum(np.sqrt(np.minimum(t, tgt) / tgt), -1)
    while len(chosen) < n_cand and alive.any():
        m = alive.copy()
        if len(chosen) < n_quota:
            m &= np.array([quota.get(c, 0) > 0 for c in city])
        if not m.any():
            break
        g = util(tot + V) - util(tot) + 1e-4 * V.sum(1)
        g[~m] = -np.inf
        i = int(np.argmax(g)); chosen.append(i); tot += V[i]
        quota[city[i]] -= 1; alive &= rid != rid[i]
    out = [dict(rows[i], rank=n) for n, i in enumerate(chosen)]
    (META / "candidates.json").write_text(json.dumps(out, indent=1))
    from collections import Counter
    print("cities:", Counter(r["city"] for r in out))
    print("chunk totals:", dict(zip(CATS, tot.astype(int))))
    print("rides with a reverse window:", len(set(r["ride"] for r in rows if r["counts"]["reverse"] > 0)))


if __name__ == "__main__":
    main()
