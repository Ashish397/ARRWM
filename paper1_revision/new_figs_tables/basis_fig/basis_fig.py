#!/usr/bin/env python3
"""Main-text Section 3 figure: (a,b) PC0/PC1 displacement fields cropped from Figures/pca_components_flowfields.png,
(c,d) PCA action vs rover telemetry redrawn at print size from flight_pack/results/pca_to_rover_map.json
(same data and binning as rebuttal/analysis/rover_map_fig/rover_map_fig.py). Writes basis_telemetry.png here."""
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

def bins(key):
    b = M[key]
    e = [tuple(float(v) for v in x["bin"].strip("[)").split(",")) for x in b]
    return (np.array([(lo + hi) / 2 for lo, hi in e]), np.array([v["median"] for v in b]),
            np.array([v["q25"] for v in b]), np.array([v["q75"] for v in b]))

fig = plt.figure(figsize=(3.35, 2.75))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.42, wspace=0.42,
                      left=0.13, right=0.985, top=0.95, bottom=0.115)
for i, (k, t) in enumerate([("pc0", "(a) PC0: throttle, 58.2% var."), ("pc1", "(b) PC1: yaw, 20.2% var.")]):
    ax = fig.add_subplot(gs[0, i]); ax.imshow(crops[k], interpolation="lanczos"); ax.set_axis_off()
    ax.set_title(t, fontsize=7, pad=3)
for i, (key, xl, yl, t, off, xlim) in enumerate([
        ("throttle_bins_rpm", "PCA throttle", "wheel speed (rpm)", "(c) throttle vs. wheel speed", None, (-0.55, 1.05)),
        ("yaw_bins_degps", "PCA yaw", "gyro yaw rate (°/s)", "(d) yaw vs. gyro", 2.7, (-1.05, 1.05))]):
    ax = fig.add_subplot(gs[1, i]); x, med, q25, q75 = bins(key)
    ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="gray", lw=0.4)
    if off is not None: ax.axhline(off, color="#555", ls=":", lw=0.7)
    ax.fill_between(x, q25, q75, color="C1", alpha=0.3, lw=0)
    ax.plot(x, med, marker="o", ms=1.8, lw=1.1, color="C1")
    ax.set_xlim(*xlim); ax.set_xlabel(xl, labelpad=1); ax.set_ylabel(yl, labelpad=1)
    ax.set_title(t, fontsize=7, pad=3); ax.grid(alpha=0.4, lw=0.4); ax.tick_params(length=2, pad=1.5)
fig.savefig(HERE / "basis_telemetry.png", dpi=400); print("wrote", HERE / "basis_telemetry.png")
