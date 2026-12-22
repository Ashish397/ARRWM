#!/usr/bin/env python3
"""Hand labels (reviewed clips) vs flow, SIFT, gyro, wheels, PCA on the real FrodoBots labelling clips.

Sign: share of hand-labelled moving chunks where sign(measure) == sign(label).
Amplitude: each moving chunk's level (small/big/tertiary = 1/2/3) is replaced by that clip's 1-5 rating
for the level; median |measure| per rating, Spearman(rating, |measure|) vs Spearman(level, |measure|).
Measure signs are fitted to the labels (Pearson sign, one bit per measure). Unclear chunks and skipped
clips are excluded. Per-chunk measures: analysis/flow/clip_vs_command_chunks.csv (+ wheel rpm from
real_clips_motion_raw.csv, same chunk grid).
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
LEVEL = {1: "weak", 2: "strong", 3: "tertiary"}

C = pd.read_csv(HERE.parent / "analysis/flow/clip_vs_command_chunks.csv")
R = pd.read_csv(HERE.parent / "real_clips_motion_raw.csv")
assert (C["clip"].values == R["clip"].values).all() and (C["j"].values == R["chunk"].values).all()
C["wheel_turn"] = 0.5 * ((R.wheel_rpm_0 + R.wheel_rpm_2) - (R.wheel_rpm_1 + R.wheel_rpm_3))

rows = []
for f in sorted(glob.glob(str(HERE / "labels/clip_*.json"))):
    d = json.load(open(f))
    if d.get("skipped") or d.get("reviewed") is False:
        continue
    rat = d.get("magnitude_ratings") or {}
    for c in d["chunks"]:
        if c.get("throttle") is None:
            continue
        r = {"clip": d["clip"], "j": c["k"], "throttle": c["throttle"], "yaw": c["yaw"]}
        for ax in ("throttle", "yaw"):
            v = c[ax]
            r[ax + "_rating"] = 0 if v == 0 else (rat.get(ax, {}).get(LEVEL[abs(v)]) if abs(v) in LEVEL else None)
        rows.append(r)
H = pd.DataFrame(rows)
D = H.merge(C, on=["clip", "j"], how="left")
print(f"clips {D["clip"].nunique()}, labelled chunks {len(D)}")

AX = {"throttle": [("optical flow", "flow_fwd"), ("SIFT", "sift_fwd"), ("wheel speed", "wheel"), ("PCA", "pca_fwd")],
      "yaw": [("optical flow", "flow_yaw"), ("SIFT", "sift_yaw"), ("gyro", "gyro"), ("wheel difference", "wheel_turn"),
              ("PCA", "pca_yaw")]}
out = {}
for ax, ms in AX.items():
    mv = D[D[ax] != 0]
    sign_rows, ampl = [], {}
    for name, col in ms:
        k = mv[col].notna()
        s = np.sign(stats.pearsonr(mv[ax][k], mv[col][k])[0])
        x = s * D[col]
        kk = mv.index[k]
        sign_rows.append((name, 100 * np.mean(np.sign(x[kk]) == np.sign(D.loc[kk, ax])), len(kk)))
        D["abs_" + col] = D[col].abs()
    print(f"\n{ax.upper()} SIGN (hand label = truth, moving chunks)")
    for name, a, n in sign_rows:
        print(f"  {name:18s} {a:5.1f}%  n={n}")

    print(f"\n{ax.upper()} AMPLITUDE: median |measure| by your rating")
    t = D[D[ax + "_rating"].notna()].copy()
    t["r"] = t[ax + "_rating"].astype(int)
    g = t.groupby("r")
    tab = pd.DataFrame({"n chunks": g.size(), "n clips": g["clip"].nunique()})
    for name, col in ms:
        tab[name] = g["abs_" + col].median()
    print(tab.to_string(float_format=lambda v: f"{v:.3g}"))
    m = t[t.r > 0]
    lv = m[ax].abs()
    print(f"  Spearman on moving chunks (n={len(m)}, {m["clip"].nunique()} clips; unrated levels dropped: "
          f"{int(((D[ax] != 0) & D[ax + '_rating'].isna()).sum())} chunks)")
    for name, col in ms:
        k = m["abs_" + col].notna()
        print(f"  {name:18s} rating {stats.spearmanr(m.r[k], m['abs_' + col][k])[0]:.2f}   "
              f"level {stats.spearmanr(lv[k], m['abs_' + col][k])[0]:.2f}   n={int(k.sum())}")
    out[ax] = tab
D.to_csv(HERE / "hand_labels_vs_measures.csv", index=False)
