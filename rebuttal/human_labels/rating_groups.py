#!/usr/bin/env python3
"""Each clip's rated speed levels (clip x weak/strong/tertiary) vs the measures. One row per rated level:
your rating, and the median |measure| over that level's chunks, as a rank among all rated levels (100 = strongest).
Run amplitude_trend.py first. Writes rating_groups.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "hand_labels_vs_measures.csv")
LEVEL = {1: "weak", 2: "strong", 3: "tertiary"}
AX = {"throttle": [("flow", "flow_fwd"), ("PCA", "pca_fwd"), ("wheels", "wheel")],
      "yaw": [("flow", "flow_yaw"), ("PCA", "pca_yaw"), ("gyro", "gyro"), ("wheels", "wheel_turn")]}
out = []
for ax, ms in AX.items():
    M = D[(D[ax] != 0) & D[ax + "_rating"].notna()].copy()
    M["level"] = M[ax].abs().map(LEVEL)
    agg = {name: (col, lambda s: s.abs().median()) for name, col in ms}
    G = M.groupby(["clip", "level"]).agg(n=(ax, "size"), rating=(ax + "_rating", "first"), **agg).reset_index()
    G = G[G.n >= 5]
    for name, _ in ms:
        G[name + "_rank"] = (G[name].rank(pct=True) * 100).round(0)
    G["your_rank"] = (G.rating.rank(pct=True) * 100).round(0)
    G["flow_pca_rank"] = (G.flow_rank + G.PCA_rank) / 2
    G["gap"] = G.your_rank - G.flow_pca_rank
    G.insert(0, "axis", ax)
    out.append(G)
O = pd.concat(out)
O.to_csv(HERE / "rating_groups.csv", index=False)
pd.set_option("display.width", 250)
for ax, G in O.groupby("axis", sort=False):
    cols = ["clip", "level", "n", "rating", "flow_rank", "PCA_rank"] + [c for c in G.columns if c.endswith("_rank") and c not in ("flow_rank", "PCA_rank", "your_rank")] + ["gap"]
    print(f"\n{ax}: {len(G)} rated levels")
    print(G.sort_values("flow_pca_rank", ascending=False)[cols].to_string(index=False))
