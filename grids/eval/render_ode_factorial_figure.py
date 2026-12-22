#!/usr/bin/env python3
"""Render the ODE-stage figure as the 2x2 factorial it actually is.

The ODE comparison varies two things independently: the context the student is
trained on (the teacher's own cache-aligned rollout, or a teacher-forced clean
prefix) and the transfer loss (spatially local Gaussian KL, or pointwise MSE).
Laying the five arms out as a flat strip hides that; a reader cannot tell which
neighbouring pair isolates the loss and which isolates the context.

This renders the same bands as ``panel32_render_six_axis_overall.py`` -- and
imports its colours so the three paper figures stay one visual language -- on a
2x3 grid whose rows are the context source and whose columns are the loss.  The
loss comparison is then always a left-right neighbour and the context
comparison always an up-down neighbour.  minWM sits in the teacher-forced row
because its ODE stage is teacher-forced, so its placement carries the same
claim the text makes.  The free cell holds the legend.

Input is any ``six_axis_plot_summary.csv`` containing the five ODE rows.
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

# (row, column) -> model_id.  Row 0 is the cache-aligned rollout context this
# paper introduces; row 1 is the teacher-forced context everything else uses.
GRID = {
    (0, 0): "ours_kl4rung",
    (0, 1): "ours_mse4rung",
    (1, 0): "ours_tf_kl4rung",
    (1, 1): "ours_tf_mse4rung",
    (1, 2): "minwm_ode",
}
LEGEND_CELL = (0, 2)
COLUMN_TITLES = ("Local Gaussian KL", "Pointwise MSE", "External reference")
ROW_TITLES = ("Cache-aligned\nteacher rollout\n(ours)", "Teacher-forced\nclean prefix")
PANEL_LABELS = {"minwm_ode": "minWM 1.3B"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=240)
    return parser.parse_args()


def load(summary_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(summary_path)
    frame = frame[frame["group"] == "ode"]
    missing = set(GRID.values()) - set(frame["model_id"])
    if missing:
        raise SystemExit(f"summary is missing ODE arms: {sorted(missing)}")
    return frame


def main() -> None:
    args = parse_args()
    summary = load(args.summary)

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 10.0,
    })
    fig, axes = plt.subplots(
        2, 3, figsize=(14.2, 8.0), sharex=True, sharey=True, squeeze=False
    )
    x = np.asarray((0,) + tuple(ENDPOINTS), dtype=float)

    # One y-scale for every panel, so panel heights are directly comparable.
    totals = summary[[f"{metric}_rate_pct" for metric in BAND_METRICS]].sum(axis=1)
    ymax = max(100, int(math.ceil((float(totals.max()) + 8) / 50.0) * 50))

    for (row, column), model_id in GRID.items():
        ax = axes[row][column]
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
        if model_id in PANEL_LABELS:
            ax.text(0.03, 0.95, PANEL_LABELS[model_id], transform=ax.transAxes,
                    ha="left", va="top", fontweight="bold", fontsize=11.5)
        ax.set_xlim(-0.7, 30.7)
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.grid(True, color="#D7D7D7", linewidth=0.6, alpha=0.75)

    for column, title in enumerate(COLUMN_TITLES):
        axes[0][column].set_title(title, fontweight="bold", fontsize=12.5, pad=10)
    # The external column has no cache-aligned counterpart, so its one panel is
    # titled where it sits rather than at the top of an otherwise empty column.
    axes[0][LEGEND_CELL[1]].set_title("", pad=10)
    axes[1][2].set_title(COLUMN_TITLES[2], fontweight="bold", fontsize=12.5, pad=10)

    for row, title in enumerate(ROW_TITLES):
        axes[row][0].set_ylabel("Stacked rates (%)")
        axes[row][0].annotate(
            title, xy=(0, 0.5), xytext=(-axes[row][0].yaxis.labelpad - 52, 0),
            xycoords=axes[row][0].yaxis.label, textcoords="offset points",
            ha="center", va="center", rotation=90,
            fontweight="bold", fontsize=12.5,
        )
    for column in range(3):
        axes[1][column].set_xlabel("Endpoint (s)")
    # Row 0 has no panel beneath it in the external column, so that column's
    # tick labels would otherwise be suppressed by sharex.
    axes[0][2].axis("off")

    handles = [
        Patch(facecolor=BAND_COLORS[metric], label=BAND_LABELS[metric], alpha=0.80)
        for metric in BAND_METRICS
    ]
    handles.extend([
        Line2D([0], [0], color="#00843D", marker="o", linestyle="--",
               linewidth=2.3, markersize=3.2,
               label="Clean on all 6 axes\nthrough endpoint"),
        Line2D([0], [0], color="#111111", marker="o", linewidth=1.7,
               markersize=2.8, label="Sum of marginal\nfailure rates"),
    ])
    axes[0][LEGEND_CELL[1]].legend(
        handles=handles, loc="center", ncol=2, frameon=False,
        handlelength=1.6, borderpad=0.0, labelspacing=0.9, columnspacing=1.4,
    )

    fig.tight_layout(h_pad=1.6, w_pad=1.1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
