#!/usr/bin/env python3
"""Main-text Figure 1 (full width): (a,b) PC0/PC1 displacement fields, (c,d) PCA action vs rover telemetry
(same data as new_figs_tables/basis_fig/basis_fig.py), (e,f) three successive chunks of each tracked
real sequence from the former appendix figure (Figures/taipei_17683_2p5s.png, madrid_18813_2p5s.png)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
FIG = Path.home() / "ARRWM/paper1_revision/ActionForcing/Figures"
M = json.loads((Path.home() / "ARRWM/rebuttal/flight_pack/results/pca_to_rover_map.json").read_text())
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
src = np.asarray(Image.open(FIG / "pca_components_flowfields.png").convert("RGB"))
crops = {"pc0": src[57:503, 58:505], "pc1": src[57:503, 591:1038]}
PANELS = [(0, 1024), (1030, 2054), (2060, 3084), (3090, 4114), (4120, 5144)]

def strip(name, idx):
    a = np.asarray(Image.open(FIG / name).convert("RGB"))[24:600]
    gap = np.full((a.shape[0], 14, 3), 255, np.uint8)
    parts = []
    for k, i in enumerate(idx):
        if k: parts.append(gap)
        parts.append(a[:, PANELS[i][0]:PANELS[i][1]])
    return np.concatenate(parts, 1)

def bins(key):
    b = M[key]
    e = [tuple(float(v) for v in x["bin"].strip("[)").split(",")) for x in b]
    return (np.array([(lo + hi) / 2 for lo, hi in e]), np.array([v["median"] for v in b]),
            np.array([v["q25"] for v in b]), np.array([v["q75"] for v in b]))

fig = plt.figure(figsize=(6.75, 2.12))
top = fig.add_gridspec(1, 4, width_ratios=[0.78, 0.78, 1, 1], wspace=0.38,
                       left=0.045, right=0.995, top=0.94, bottom=0.51)
for i, (k, t) in enumerate([("pc0", "(a) PC0: throttle, 58.2% var."), ("pc1", "(b) PC1: yaw, 20.2% var.")]):
    ax = fig.add_subplot(top[0, i]); ax.imshow(crops[k], interpolation="lanczos"); ax.set_axis_off()
    ax.set_title(t, fontsize=7, pad=2)
for i, (key, xl, yl, t, off, xlim) in enumerate([
        ("throttle_bins_rpm", "PCA throttle", "wheel speed (rpm)", "(c) throttle vs. wheel speed", None, (-0.55, 1.05)),
        ("yaw_bins_degps", "PCA yaw", "gyro yaw rate (°/s)", "(d) yaw vs. gyro", 2.7, (-1.05, 1.05))]):
    ax = fig.add_subplot(top[0, 2 + i]); x, med, q25, q75 = bins(key)
    ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="gray", lw=0.4)
    if off is not None: ax.axhline(off, color="#555", ls=":", lw=0.7)
    ax.fill_between(x, q25, q75, color="C1", alpha=0.3, lw=0)
    ax.plot(x, med, marker="o", ms=1.8, lw=1.1, color="C1")
    ax.set_xlim(*xlim); ax.set_xlabel(xl, labelpad=0.5); ax.set_ylabel(yl, labelpad=1)
    ax.set_title(t, fontsize=7, pad=2); ax.grid(alpha=0.4, lw=0.4); ax.tick_params(length=2, pad=1.5)
bot = fig.add_gridspec(1, 2, wspace=0.03, left=0.005, right=0.995, top=0.30, bottom=0.0)
for i, (name, idx, t) in enumerate([("taipei_17683_2p5s.png", [1, 2, 3], "(e) real sequence 1, successive 0.6 s chunks"),
                                    ("madrid_18813_2p5s.png", [0, 1, 2], "(f) real sequence 2, successive 0.6 s chunks")]):
    ax = fig.add_subplot(bot[0, i]); ax.imshow(strip(name, idx), interpolation="lanczos", aspect="equal")
    ax.set_axis_off(); ax.set_title(t, fontsize=7, pad=2)
out = FIG / "basis_telemetry_tracks.png"
fig.savefig(out, dpi=450); print("wrote", out)
