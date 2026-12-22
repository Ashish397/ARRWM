#!/usr/bin/env python3
"""Second labeller (B): agreement with labeller A on the shared clips, and the ruK1 validation table per labeller.

A = labels_blind/ (the blind set used for the rebuttal), B = labels_B/labels/. Skipped clips, drafts and unclear
chunks are left out, as in amplitude_trend.py. Hand value = sign(label) x that clip's 1-5 rating for the level.
Measures: analysis/flow/clip_vs_command_chunks_62.csv (extend_measures.py); wheel_turn = its `diff` column.

Table 1 (shared clips, chunks both labelled): direction {-,0,+} agreement and Cohen's kappa; same-direction share
on chunks both call moving; Pearson of the signed hand values; Pearson of |hand value| on chunks both call moving.
Table 2: the ruK1 table (auc_tables.py definitions) for A, B, and A+B pooled (one row per labeller-chunk).
Writes labeller_b_agreement.csv and labeller_b_auc.csv.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
LEVEL = {1: "weak", 2: "strong", 3: "tertiary"}
M = pd.read_csv(HERE.parent / "analysis/flow/clip_vs_command_chunks_62.csv").rename(columns={"diff": "wheel_turn"})


def load(pattern, who):
    rows = []
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f))
        if d.get("skipped") or d.get("reviewed") is False:
            continue
        rat = d.get("magnitude_ratings") or {}
        for c in d["chunks"]:
            if c.get("throttle") is None:
                continue
            r = {"who": who, "clip": d["clip"], "j": c["k"], "throttle": c["throttle"], "yaw": c["yaw"]}
            for ax in ("throttle", "yaw"):
                v = c[ax]
                rating = 0 if v == 0 else (rat.get(ax, {}).get(LEVEL[abs(v)]) if abs(v) in LEVEL else None)
                r["hand_" + ax[:3]] = np.nan if rating is None else np.sign(v) * rating
            rows.append(r)
    return pd.DataFrame(rows)


A = load(str(HERE / "labels_blind/clip_*.json"), "A")
B = load(str(HERE / "labels_B/labels/clip_*.json"), "B")
shared = sorted(set(A["clip"]) & set(B["clip"]))
print(f"A: {A['clip'].nunique()} clips, {len(A)} chunks; B: {B['clip'].nunique()} clips, {len(B)} chunks; "
      f"shared clips: {len(shared)} ({', '.join(c[-3:] for c in shared)})")


def kappa(a, b, levels=(-1, 0, 1)):
    po = np.mean(a == b)
    pe = sum(np.mean(a == v) * np.mean(b == v) for v in levels)
    return (po - pe) / (1 - pe)


# Table 1: A vs B on shared clips
S = A[A["clip"].isin(shared)].merge(B[B["clip"].isin(shared)], on=["clip", "j"], suffixes=("_A", "_B"))
rows = []
for ax, h in (("throttle", "hand_thr"), ("yaw", "hand_yaw")):
    da, db = np.sign(S[ax + "_A"]).values, np.sign(S[ax + "_B"]).values
    both = (da != 0) & (db != 0)
    k = S[h + "_A"].notna() & S[h + "_B"].notna()
    kb = k & both
    rows.append(dict(axis=ax, n_chunks=len(S), direction_agreement_pct=100 * np.mean(da == db), cohen_kappa=kappa(da, db),
                     A_moving_pct=100 * np.mean(da != 0), B_moving_pct=100 * np.mean(db != 0),
                     n_both_moving=int(both.sum()), same_direction_pct=100 * np.mean(da[both] == db[both]),
                     opposite_direction_n=int((da[both] == -db[both]).sum()),
                     A_moving_B_still_n=int(((da != 0) & (db == 0)).sum()), B_moving_A_still_n=int(((db != 0) & (da == 0)).sum()),
                     n_rated=int(k.sum()), signed_pearson=stats.pearsonr(S[h + "_A"][k], S[h + "_B"][k])[0],
                     n_rated_both_moving=int(kb.sum()),
                     strength_pearson=stats.pearsonr(S[h + "_A"][kb].abs(), S[h + "_B"][kb].abs())[0]))
T1 = pd.DataFrame(rows)
T1.to_csv(HERE / "labeller_b_agreement.csv", index=False)
print("\nTable 1. Labeller A vs labeller B on the shared clips")
print(T1.T.to_string(header=False, float_format=lambda v: f"{v:.3f}"))


# Table 2: ruK1 table per labeller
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
rows = []
for who, H in (("A", A), ("B", B), ("A+B", pd.concat([A, B]))):
    D = H.merge(M, on=["clip", "j"], how="left")
    for name, *axes in SETUP:
        for ax, (truth, meas, thr) in zip(("throttle", "yaw"), axes):
            rows.append(dict(labeller=who, n_clips=D["clip"].nunique(), row=name, axis=ax, **score(D, truth, meas, thr)))
T2 = pd.DataFrame(rows)
T2.to_csv(HERE / "labeller_b_auc.csv", index=False)
print("\nTable 2. ruK1 table per labeller (AUC, signed r, strength r)")
for who, g in T2.groupby("labeller", sort=False):
    print(f"\n{who} ({g.n_clips.iloc[0]} clips)")
    w = g.pivot(index="row", columns="axis", values=["auc", "r", "strength", "n_moving"]).reindex([s[0] for s in SETUP])
    print(w.to_string(float_format=lambda v: f"{v:.3f}"))
