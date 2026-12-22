#!/usr/bin/env python3
"""Same tables as with hand labels as truth, but wheel speed = truth for throttle and gyro = truth for yaw.
Chunks: the hand-labelled clips (run amplitude_trend.py first). Moving = |wheel| > 20 rpm / |gyro| > 20 deg/s.
Direction agreement and kappa on moving chunks; signed Pearson on all chunks; size Pearson (|x| vs |truth|) on
moving chunks. Measure signs fitted to the truth (one bit each)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "hand_labels_vs_measures.csv")
D["hand_thr"] = np.sign(D.throttle) * D.throttle_rating
D["hand_yaw"] = np.sign(D.yaw) * D.yaw_rating
AX = {"throttle": ("wheel", 20, [("Optical flow", "flow_fwd"), ("SIFT", "sift_fwd"), ("PCA", "pca_fwd"), ("Your labels", "hand_thr")]),
      "yaw": ("gyro", 20, [("Optical flow", "flow_yaw"), ("SIFT", "sift_yaw"), ("Wheel difference", "wheel_turn"), ("PCA", "pca_yaw"),
                           ("Your labels", "hand_yaw")])}


def kappa(a, b):
    po = np.mean(a == b)
    pe = sum(np.mean(a == v) * np.mean(b == v) for v in (-1, 1))
    return (po - pe) / (1 - pe)


rows = []
for ax, (gt, thr, ms) in AX.items():
    for name, col in ms:
        k = D[gt].notna() & D[col].notna()
        mv = k & (D[gt].abs() > thr)
        s = np.sign(stats.pearsonr(D[gt][k], D[col][k])[0])
        x, g = s * D[col], D[gt]
        rows.append(dict(axis=ax, truth=gt, measure=name, n_moving=int(mv.sum()),
                         direction_agreement_pct=100 * np.mean(np.sign(x[mv]) == np.sign(g[mv])),
                         kappa=kappa(np.sign(g[mv]).values, np.sign(x[mv]).values),
                         n_all=int(k.sum()), signed_pearson=stats.pearsonr(g[k], x[k])[0],
                         size_pearson=stats.pearsonr(g[mv].abs(), x[mv].abs())[0]))
T = pd.DataFrame(rows)
T.to_csv(HERE / "sensor_gt_tables.csv", index=False)
print(T.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
