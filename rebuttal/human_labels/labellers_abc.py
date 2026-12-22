#!/usr/bin/env python3
"""Three labellers: pairwise agreement on the 10 shared clips, and the ruK1 validation table per labeller.

A = labels_blind/, B = labels_B/labels/ (assignment B; arrived as handout/labels_c.zip), C = labels_C/labels/
(assignment C; arrived as handout/labels_b.zip). C did the reaction test after labelling, so every C clip was
chunked with no reaction delay, and C labelled turns while reversing as a steering input. C is used as
handout/B_review/labels (recalibrate_c.py: C's delay applied, turns flipped on chunks C marked reversing; C will not
review them, so those files stay drafts); "C (delay only)" is reported alongside. Definitions as labeller_b.py. Writes labellers_abc_agreement.csv and labellers_abc_auc.csv.
"""
import glob
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from relag import relagged

HERE = Path(__file__).resolve().parent
LEVEL = {1: "weak", 2: "strong", 3: "tertiary"}
M = pd.read_csv(HERE.parent / "analysis/flow/clip_vs_command_chunks_62.csv").rename(columns={"diff": "wheel_turn"})
C_LAG = 0.468  # C's reaction test, (513 + 423) / 2 ms


def load(pattern, who, lag=None, drafts=False):
    rows = []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if d.get("skipped") or (d.get("reviewed") is False and not drafts):
            continue
        rat = d.get("magnitude_ratings") or {}
        for c in (d["chunks"] if lag is None else relagged(d, lag)):
            if c.get("throttle") is None:
                continue
            r = {"who": who, "clip": d["clip"], "j": c["k"], "throttle": c["throttle"], "yaw": c["yaw"]}
            for ax in ("throttle", "yaw"):
                v = c[ax]
                rating = 0 if v == 0 else (rat.get(ax, {}).get(LEVEL[abs(v)]) if abs(v) in LEVEL else None)
                r["hand_" + ax[:3]] = np.nan if rating is None else np.sign(v) * rating
            rows.append(r)
    return pd.DataFrame(rows)


L = {"A": load(str(HERE / "labels_blind/clip_*.json"), "A"),
     "B": load(str(HERE / "labels_B/labels/clip_*.json"), "B"),
     "C": load(str(HERE / "handout/B_review/labels/clip_*.json"), "C", drafts=True),
     "C (delay only)": load(str(HERE / "labels_C/labels/clip_*.json"), "C (delay only)", lag=C_LAG)}
shared = sorted(set(L["A"]["clip"]) & set(L["B"]["clip"]) & set(L["C"]["clip"]))
for k, D in L.items():
    print(f"{k}: {D['clip'].nunique()} clips, {len(D)} chunks")
print(f"shared by all three: {len(shared)} clips ({', '.join(c[-3:] for c in shared)})")


def kappa(a, b, levels=(-1, 0, 1)):
    po = np.mean(a == b)
    pe = sum(np.mean(a == v) * np.mean(b == v) for v in levels)
    return (po - pe) / (1 - pe)


rows = []
for x, y in [("A", "B"), ("A", "C"), ("B", "C"), ("A", "C (delay only)"), ("B", "C (delay only)")]:
    S = L[x][L[x]["clip"].isin(shared)].merge(L[y][L[y]["clip"].isin(shared)], on=["clip", "j"], suffixes=("_1", "_2"))
    for ax, h in (("throttle", "hand_thr"), ("yaw", "hand_yaw")):
        d1, d2 = np.sign(S[ax + "_1"]).values, np.sign(S[ax + "_2"]).values
        both = (d1 != 0) & (d2 != 0)
        k = S[h + "_1"].notna() & S[h + "_2"].notna()
        kb = k & both
        rows.append(dict(pair=f"{x} vs {y}", axis=ax, n_chunks=len(S), direction_agreement_pct=100 * np.mean(d1 == d2),
                         cohen_kappa=kappa(d1, d2), first_moving_pct=100 * np.mean(d1 != 0), second_moving_pct=100 * np.mean(d2 != 0),
                         n_both_moving=int(both.sum()), same_direction_pct=100 * np.mean(d1[both] == d2[both]),
                         opposite_direction_n=int((d1[both] == -d2[both]).sum()),
                         signed_pearson=stats.pearsonr(S[h + "_1"][k], S[h + "_2"][k])[0], n_rated_both_moving=int(kb.sum()),
                         strength_pearson=stats.pearsonr(S[h + "_1"][kb].abs(), S[h + "_2"][kb].abs())[0]))
T1 = pd.DataFrame(rows)
T1.to_csv(HERE / "labellers_abc_agreement.csv", index=False)
print("\nTable 1. Pairwise agreement on the shared clips")
print(T1.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def auc(pos, neg):
    r = stats.rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def score(D, truth, meas, thr):
    k = D[truth].notna() & D[meas].notna()
    g, x = D[truth][k], D[meas][k]
    x = x * np.sign(stats.pearsonr(g, x)[0])
    mv = g.abs() > thr
    return dict(n=int(k.sum()), n_moving=int(mv.sum()), n_pos=int((g[mv] > 0).sum()), n_neg=int((g[mv] < 0).sum()),
                auc=auc(x[mv & (g > 0)].values, x[mv & (g < 0)].values), r=stats.pearsonr(g, x)[0],
                strength=stats.pearsonr(g[mv].abs(), x[mv].abs())[0])


SETUP = [("PCA vs human", ("hand_thr", "pca_fwd", 0), ("hand_yaw", "pca_yaw", 0)),
         ("PCA vs wheels/gyro", ("wheel", "pca_fwd", 20), ("gyro", "pca_yaw", 20)),
         ("Flow vs human", ("hand_thr", "flow_fwd", 0), ("hand_yaw", "flow_yaw", 0)),
         ("Wheels/gyro vs human", ("hand_thr", "wheel", 0), ("hand_yaw", "gyro", 0))]
GROUPS = [("A", L["A"]), ("B", L["B"]), ("C", L["C"]), ("C (delay only)", L["C (delay only)"]),
          ("A+B+C", pd.concat([L["A"], L["B"], L["C"]]))]
rows = []
for who, H in GROUPS:
    D = H.merge(M, on=["clip", "j"], how="left")
    for name, *axes in SETUP:
        for ax, (truth, meas, thr) in zip(("throttle", "yaw"), axes):
            if who == "A+B+C" and truth in ("wheel", "gyro"):
                D1 = D.drop_duplicates(["clip", "j"])  # sensor rows: one per chunk, not one per labeller
            else:
                D1 = D
            rows.append(dict(labeller=who, n_clips=D1["clip"].nunique(), row=name, axis=ax, **score(D1, truth, meas, thr)))
T2 = pd.DataFrame(rows)
T2.to_csv(HERE / "labellers_abc_auc.csv", index=False)
print("\nTable 2. ruK1 table per labeller")
for who, g in T2.groupby("labeller", sort=False):
    print(f"\n{who} ({g.n_clips.max()} clips)")
    w = g.pivot(index="row", columns="axis", values=["auc", "r", "strength", "n_moving"]).reindex([s[0] for s in SETUP])
    print(w.to_string(float_format=lambda v: f"{v:.3f}"))
