#!/usr/bin/env python3
"""Three-way direction (backward/none/forward, right/none/left) for every measure and the truth.
Truth = wheel speed (throttle) / gyro (yaw), moving above 20 rpm / 20 deg/s. Each measure's 'none' band is
matched to the truth's: the |value| below which the same share of chunks falls as the truth has below 20
(same physical threshold, in each measure's own units). Your labels: 0 = none. Agreement and Cohen's
kappa over all chunks; signed Pearson on all chunks; size Pearson on chunks the truth calls moving."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
D = pd.read_csv(HERE / "hand_labels_vs_measures.csv")
D["hand_thr"] = np.sign(D.throttle) * D.throttle_rating
D["hand_yaw"] = np.sign(D.yaw) * D.yaw_rating
TRUTH_BAND = 20.0
AX = {"throttle": ("wheel", [("Optical flow", "flow_fwd"), ("SIFT", "sift_fwd"), ("PCA", "pca_fwd"), ("Your labels", "hand_thr")]),
      "yaw": ("gyro", [("Optical flow", "flow_yaw"), ("SIFT", "sift_yaw"), ("Wheel difference", "wheel_turn"), ("PCA", "pca_yaw"),
                       ("Your labels", "hand_yaw")])}


def band(col, gt, k):
    if col.startswith("hand_"):
        return 0.5
    return D[col][k].abs().quantile(np.mean(D[gt][k].abs() <= TRUTH_BAND))


def cls(x, b):
    return np.where(x > b, 1, np.where(x < -b, -1, 0))


def kappa(a, b):
    po = np.mean(a == b)
    pe = sum(np.mean(a == v) * np.mean(b == v) for v in (-1, 0, 1))
    return (po - pe) / (1 - pe)


rows = []
for ax, (gt, ms) in AX.items():
    gb = TRUTH_BAND
    for name, col in ms:
        k = D[gt].notna() & D[col].notna()
        s = np.sign(stats.pearsonr(D[gt][k], D[col][k])[0])
        x, g = (s * D[col])[k].values, D[gt][k].values
        xb = band(col, gt, k)
        cg, cx = cls(g, gb), cls(x, xb)
        mv = cg != 0
        rows.append(dict(axis=ax, truth=gt, truth_band=gb, measure=name, measure_band=xb, n=int(k.sum()),
                         truth_moving=int(mv.sum()), agreement_pct=100 * np.mean(cg == cx), kappa=kappa(cg, cx),
                         moving_called_right_pct=100 * np.mean(cx[mv] == cg[mv]), moving_called_none_pct=100 * np.mean(cx[mv] == 0),
                         moving_called_opposite_pct=100 * np.mean(cx[mv] == -cg[mv]),
                         signed_pearson=stats.pearsonr(g, x)[0], size_pearson=stats.pearsonr(np.abs(g[mv]), np.abs(x[mv]))[0]))
T = pd.DataFrame(rows)
T.to_csv(HERE / "three_way_sensor_gt.csv", index=False)
print(T.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
