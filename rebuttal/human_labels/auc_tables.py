#!/usr/bin/env python3
"""Threshold-free direction score (ROC AUC) plus signed and size Pearson.
Direction AUC: on chunks where the truth clearly moves (wheels > 20 rpm / gyro > 20 deg/s, or a nonzero hand
label), the probability that a randomly chosen forward (left) chunk gets a higher measure value than a randomly
chosen backward (right) chunk; ties count half. 0.5 = chance, 1 = perfect. No threshold on the measure.
Truth: wheel speed / gyro, or the hand labels. Run amplitude_trend.py first. Writes auc_tables.csv."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "hand_labels_vs_measures.csv")
D["hand_thr"] = np.sign(D.throttle) * D.throttle_rating
D["hand_yaw"] = np.sign(D.yaw) * D.yaw_rating
SETUPS = [("throttle", "wheel", 20, [("Optical flow", "flow_fwd"), ("SIFT", "sift_fwd"), ("PCA", "pca_fwd"), ("Your labels", "hand_thr")]),
          ("yaw", "gyro", 20, [("Optical flow", "flow_yaw"), ("SIFT", "sift_yaw"), ("Wheel difference", "wheel_turn"),
                               ("PCA", "pca_yaw"), ("Your labels", "hand_yaw")]),
          ("throttle", "hand_thr", 0, [("Optical flow", "flow_fwd"), ("SIFT", "sift_fwd"), ("Wheel speed", "wheel"), ("PCA", "pca_fwd")]),
          ("yaw", "hand_yaw", 0, [("Optical flow", "flow_yaw"), ("SIFT", "sift_yaw"), ("Gyro", "gyro"), ("Wheel difference", "wheel_turn"),
                                  ("PCA", "pca_yaw")])]


def auc(pos, neg):
    r = stats.rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


rows = []
for ax, gt, thr, ms in SETUPS:
    for name, col in ms:
        k = D[gt].notna() & D[col].notna()
        s = np.sign(stats.pearsonr(D[gt][k], D[col][k])[0])
        x, g = s * D[col][k], D[gt][k]
        mv = g.abs() > thr
        rows.append(dict(axis=ax, truth=gt, measure=name, n_moving=int(mv.sum()),
                         n_pos=int((g[mv] > 0).sum()), n_neg=int((g[mv] < 0).sum()),
                         direction_auc=auc(x[mv & (g > 0)].values, x[mv & (g < 0)].values),
                         n_all=int(k.sum()), signed_pearson=stats.pearsonr(g, x)[0],
                         size_pearson=stats.pearsonr(g[mv].abs(), x[mv].abs())[0]))
T = pd.DataFrame(rows)
T.to_csv(HERE / "auc_tables.csv", index=False)
print(T.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
