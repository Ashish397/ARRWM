#!/usr/bin/env python3
"""Render a six-axis overall grid with a tight layout and legible labels.

``panel32_render_six_axis_overall.py`` reserves a fixed fraction of the figure
for the legend (``rect=(0, 0.15, 1, 1)``) and then also saves with
``bbox_inches="tight"``.  The reserved strip is therefore kept even though the
tight bounding box would have cropped it, which leaves a wide band of dead
white space between the axes and the legend and shrinks the plots.  Here the
legend is anchored just below the axes and the tight bounding box is allowed to
absorb it, so no space is reserved and the panels keep the full figure.

Bands, colours, and band order are imported from that module so the rendered
figures remain one visual language with the rest of the paper.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from panel32_render_six_axis_overall import (
    BAND_COLORS,
    BAND_LABELS,
    BAND_METRICS,
    ENDPOINTS,
)

# Shortened in-panel labels; the paper's prose carries the parameter counts.
LABEL_TRIM = ((" 1.3B", ""), (" 5B", ""), (" (ODE)", ""))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--group", default="main")
    parser.add_argument("--models", help="comma-separated model_id order")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ncols", type=int, default=3)
    parser.add_argument("--figsize", default="14.2,7.8")
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--hpad", type=float, default=0.4)
    parser.add_argument("--wpad", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = pd.read_csv(args.summary)
    summary = summary[summary["group"] == args.group]
    if summary.empty:
        raise SystemExit(f"no rows for group {args.group!r}")
    order = (
        args.models.split(",") if args.models
        else list(summary["model_id"].drop_duplicates())
    )
    missing = [m for m in order if m not in set(summary["model_id"])]
    if missing:
        raise SystemExit(f"summary is missing: {missing}")

    plt.rcParams.update({
        "font.size": 13.0,
        "axes.labelsize": 14.0,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "legend.fontsize": 13.0,
    })
    ncols = args.ncols
    nrows = math.ceil(len(order) / ncols)
    figsize = tuple(float(v) for v in args.figsize.split(","))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=figsize, sharex=True, sharey=True, squeeze=False
    )
    axes_flat = axes.ravel()
    x = np.asarray((0,) + tuple(ENDPOINTS), dtype=float)

    totals = summary[[f"{m}_rate_pct" for m in BAND_METRICS]].sum(axis=1)
    ymax = max(100, int(math.ceil((float(totals.max()) + 8) / 50.0) * 50))

    for index, model_id in enumerate(order):
        ax = axes_flat[index]
        rows = (
            summary[summary["model_id"] == model_id]
            .set_index("endpoint_s")
            .loc[list(ENDPOINTS)]
        )
        bands = [
            np.r_[0.0, rows[f"{metric}_rate_pct"].to_numpy(float)]
            for metric in BAND_METRICS
        ]
        clean = np.r_[100.0, rows["clean_all_six_rate_pct"].to_numpy(float)]
        ax.stackplot(
            x, bands,
            colors=[BAND_COLORS[metric] for metric in BAND_METRICS],
            alpha=0.80, edgecolor="white", linewidth=0.35,
        )
        ax.plot(x, np.sum(np.vstack(bands), axis=0), color="#111111",
                marker="o", markersize=2.8, linewidth=1.7, zorder=5)
        ax.plot(x, clean, color="#00843D", marker="o", markersize=3.2,
                linewidth=2.3, linestyle="--", zorder=6)
        label = str(rows["model_label"].iloc[0])
        for old, new in LABEL_TRIM:
            label = label.replace(old, new)
        ax.text(0.03, 0.95, label, transform=ax.transAxes, ha="left", va="top",
                fontweight="bold", fontsize=14.5)
        ax.set_xlim(-0.7, 30.7)
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.grid(True, color="#D7D7D7", linewidth=0.6, alpha=0.75)
        if index % ncols == 0:
            ax.set_ylabel("Stacked rates (%)")
        if index // ncols == nrows - 1:
            ax.set_xlabel("Endpoint (s)")

    for ax in axes_flat[len(order):]:
        ax.axis("off")

    handles = [
        Patch(facecolor=BAND_COLORS[metric], label=BAND_LABELS[metric], alpha=0.80)
        for metric in BAND_METRICS
    ]
    handles.extend([
        Line2D([0], [0], color="#00843D", marker="o", linestyle="--",
               linewidth=2.3, markersize=3.2,
               label="Clean on all 6 axes through endpoint"),
        Line2D([0], [0], color="#111111", marker="o", linewidth=1.7,
               markersize=2.8, label="Sum of marginal failure rates"),
    ])

    fig.tight_layout(h_pad=args.hpad, w_pad=args.wpad)
    # Anchor just under the axes and let bbox_inches="tight" grow the canvas
    # to fit, rather than reserving a strip that the tight box then keeps.
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.045), handlelength=1.8,
               columnspacing=1.8, handletextpad=0.7)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
