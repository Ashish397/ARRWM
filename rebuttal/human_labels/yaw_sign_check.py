#!/usr/bin/env python3
"""Spots where the hand yaw sign disagrees with optical flow and/or PCA (run amplitude_trend.py first).
Writes yaw_sign_disagreements.csv; also refreshes the hand rating columns in real_clips_motion_raw.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "hand_labels_vs_measures.csv")

R = pd.read_csv(HERE.parent / "real_clips_motion_raw.csv")
R = R[[c for c in R.columns if not c.startswith("hand_")]]
H = D[["clip", "j"]].rename(columns={"j": "chunk"})
H["hand_throttle_rating"] = np.sign(D.throttle) * D.throttle_rating
H["hand_yaw_rating"] = np.sign(D.yaw) * D.yaw_rating
R.merge(H, on=["clip", "chunk"], how="left").to_csv(HERE.parent / "real_clips_motion_raw.csv", index=False)

mv = D[D.yaw != 0].copy()
for col in ("flow_yaw", "pca_yaw"):
    k = mv[col].notna()
    mv[col + "_s"] = np.sign(stats.pearsonr(mv.yaw[k], mv[col][k])[0]) * mv[col]
mv["hs"] = np.sign(mv.yaw)
mv["f_bad"] = np.sign(mv.flow_yaw_s) != mv.hs
mv["p_bad"] = np.sign(mv.pca_yaw_s) != mv.hs
typical = mv.flow_yaw_s.abs().median()
side = lambda s: "left" if s > 0 else "right"
out = []
for clip, g in mv[mv.f_bad | mv.p_bad].sort_values(["clip", "j"]).groupby("clip"):
    run = []
    for _, r in list(g.iterrows()) + [(None, None)]:
        if run and (r is None or r.j != run[-1].j + 1 or (r.f_bad, r.p_bad, r.hs) != (run[-1].f_bad, run[-1].p_bad, run[-1].hs)):
            a = run[0]
            out.append(dict(clip=clip, start_s=round(0.6 * a.j, 1), end_s=round(0.6 * (run[-1].j + 1), 1), n_chunks=len(run),
                            your_label=side(a.hs), backward=bool(a.throttle < 0),
                            flow_says=side(-a.hs if a.f_bad else a.hs), pca_says=side(-a.hs if a.p_bad else a.hs),
                            flow_turn_strength=round(float(np.mean([x.flow_yaw_s for x in run]) / typical * a.hs * (-1 if a.f_bad else 1)), 2)))
            run = []
        if r is not None:
            run.append(r)
O = pd.DataFrame(out)
O.to_csv(HERE / "yaw_sign_disagreements.csv", index=False)
print(f"moving yaw chunks {len(mv)}; flow disagrees {int(mv.f_bad.sum())}, PCA disagrees {int(mv.p_bad.sum())}, both {int((mv.f_bad & mv.p_bad).sum())}; "
      f"backward chunks {int((mv.throttle < 0).sum())} with {int(((mv.throttle < 0) & (mv.f_bad | mv.p_bad)).sum())} disagreements")
both = O[(O.flow_says != O.your_label) & (O.pca_says != O.your_label)].sort_values("flow_turn_strength", ascending=False)
print(both.to_string(index=False))
print("\nper clip (spots):", O.groupby("clip").size().to_dict())
