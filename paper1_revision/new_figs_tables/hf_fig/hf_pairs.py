#!/usr/bin/env python3
"""HF validation figure (replaces the red hf_validation_internal.png): same-scene pairs of our variants,
one flagged by the deployed HF rule (B > 150, reference-relative B_v2 from final_flags_v2.csv) AND human-labelled
degraded (gt_hazy), one unflagged AND human-labelled clean. Scenes are fixed after a manual face review.
Writes hf_pairs.png next to this script."""
import os, sys
import numpy as np, cv2, pandas as pd
EVAL = os.path.expanduser("~/ARRWM/grids/eval"); sys.path.insert(0, EVAL)
import fleet_common as fc
HERE = os.path.dirname(os.path.abspath(__file__))
SCENES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["r15_R", "r10_BR", "r22_BL"]
NAME = {"pca8": "Default", "pca4": "pca4", "pca2": "pca2", "16node": "Batch64", "4node": "Batch16",
        "noatok": "No Act Tok", "noadaln": "No AdaLN", "nocritic": "No Critic"}
PANW = 240

d = pd.read_csv(os.path.join(EVAL, "results_hazebase.csv"))
d = d[~d.baseline_dirty.astype(bool)].copy(); d["model"] = "ours_" + d.variant.astype(str)
F = pd.read_csv(os.path.join(EVAL, "out", "final_flags_v2.csv"))[["scene", "model", "B_v2"]]
d = d.merge(F, left_on=["grid", "model"], right_on=["scene", "model"], how="left")
assert d.B_v2.notna().all()

def strip(scene, model, B, degraded):
    n, fps = fc.meta(scene, model); ctx = fc.ctx_of(model)
    end = min(n - 1, ctx + int(round(6.0 * fps)))
    gidx = list(np.linspace(ctx + int(round(fps * 0.5)), end, 4).round().astype(int))
    frames = fc.frames_at(scene, model, [ctx - 1] + gidx)
    labs = ["real context"] + [f"{(i - ctx) / fps:.1f} s" for i in gidx]
    ps = []
    for f, lb in zip(frames, labs):
        im = cv2.cvtColor(cv2.resize(f, (PANW, int(PANW * f.shape[0] / f.shape[1]))), cv2.COLOR_RGB2BGR)
        h = np.full((18, im.shape[1], 3), 30, np.uint8)
        cv2.putText(h, lb, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)
        ps.append(np.concatenate([h, im], 0))
    body = np.concatenate(ps, 1)
    col = (80, 80, 255) if degraded else (120, 255, 120)
    tag = "flagged, human: degraded" if degraded else "not flagged, human: clean"
    band = np.full((28, body.shape[1], 3), 22, np.uint8)
    v = model[len("ours_"):]
    cv2.putText(band, f"{NAME[v]}  scene {scene}   B = {B:.0f}   {tag}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1)
    return np.concatenate([band, body], 0)

rows = []
for s in SCENES:
    x = d[d.grid == s]
    deg = x[(x.B_v2 > 150) & (x.gt_hazy == 1)].sort_values("B_v2", ascending=False).iloc[0]
    clean = x[(x.B_v2 <= 150) & (x.gt_hazy == 0)]
    clean = clean[clean.variant == "pca8"] if (clean.variant == "pca8").any() else clean.sort_values("B_v2")
    c = clean.iloc[0]
    rows += [strip(s, deg.model, deg.B_v2, True), strip(s, c.model, c.B_v2, False)]
    print(s, NAME[deg.variant], round(deg.B_v2), "|", NAME[c.variant], round(c.B_v2))
W = max(r.shape[1] for r in rows)
gap = np.full((10, W, 3), 255, np.uint8)
out = []
for k, r in enumerate(rows):
    out.append(r)
    if k % 2 == 1 and k < len(rows) - 1: out.append(gap)
cv2.imwrite(os.path.join(HERE, "hf_pairs.png"), np.concatenate(out, 0)); print("wrote", os.path.join(HERE, "hf_pairs.png"))
