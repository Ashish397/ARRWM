#!/usr/bin/env python3
"""All correlation measures, hand labels (signed 1-5 ratings) as truth, real FrodoBots clips.
Run amplitude_trend.py first. Measure signs fitted to the labels (one bit each)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "hand_labels_vs_measures.csv")
AX = {"throttle": [("Optical flow", "flow_fwd"), ("SIFT", "sift_fwd"), ("Wheel speed", "wheel"), ("PCA", "pca_fwd")],
      "yaw": [("Optical flow", "flow_yaw"), ("SIFT", "sift_yaw"), ("Gyro", "gyro"), ("Wheel difference", "wheel_turn"),
              ("PCA", "pca_yaw")]}


def kappa(a, b):
    po = np.mean(a == b)
    pe = sum(np.mean(a == v) * np.mean(b == v) for v in (-1, 1))
    return (po - pe) / (1 - pe)


rows = []
for ax, ms in AX.items():
    h = np.sign(D[ax]) * D[ax + "_rating"]
    for name, col in ms:
        k = h.notna() & D[col].notna()
        mv = k & (D[ax] != 0)
        s = np.sign(stats.pearsonr(h[mv], D[col][mv])[0])
        x = s * D[col]
        hs, xs = np.sign(h[mv]), np.sign(x[mv])
        ha, xa = h[mv].abs(), x[mv].abs()
        rows.append(dict(axis=ax, measure=name,
                         n_moving=int(mv.sum()), sign_agreement_pct=100 * np.mean(hs == xs), cohen_kappa=kappa(hs, xs),
                         phi=stats.pearsonr(hs, xs)[0],
                         n_all=int(k.sum()), signed_pearson=stats.pearsonr(h[k], x[k])[0],
                         signed_spearman=stats.spearmanr(h[k], x[k])[0], signed_kendall=stats.kendalltau(h[k], x[k])[0],
                         size_pearson=stats.pearsonr(ha, xa)[0], size_spearman=stats.spearmanr(ha, xa)[0],
                         size_kendall=stats.kendalltau(ha, xa)[0]))
T = pd.DataFrame(rows)
T.to_csv(HERE / "hand_label_correlations.csv", index=False)
print(T.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
