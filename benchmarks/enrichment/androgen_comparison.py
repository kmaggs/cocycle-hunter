"""Summary figures for the pilot. Observed samples stay paired across methods."""

from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .androgen_grid import PIPES
from .androgen_stages import OUT, PANELS, SIZES
from .androgen_views import DIR, NAMES
from .cycle_plot import INK, SUB
from .early_hvg_plot import ACCENT, LINE

SLATE = "#7792a6"
TEAL = "#08756d"


def marker_view(observed):
    f = observed.pivot(index=["genes", "cells", "draw"], columns="pipeline", values="markers_r2")
    fig = plt.figure(figsize=(11.8, 7.5), facecolor="white")
    fig.text(0.044, 0.927, "Cell-cycle markers in the androgen-response cloud", weight="bold", fontsize=20, color=INK)
    fig.text(
        0.045,
        0.872,
        "Regeneration days 1–3    ·    17 S and 26 G2/M marker genes excluded from both androgen panels and the graph",
        fontsize=11.5,
        color=SUB,
    )
    for i, (filled, label) in enumerate([(False, "Without MAGIC"), (True, "With MAGIC")]):
        xp = [0.286, 0.531][i]
        fig.add_artist(
            Line2D(
                [xp],
                [0.81],
                transform=fig.transFigure,
                marker="o",
                mfc=TEAL if filled else "white",
                mec=TEAL,
                ms=7,
                mew=1.5,
                ls="none",
            )
        )
        fig.text(xp + 0.014, 0.81, label, va="center", color=INK, fontsize=11.5)
    fig.text(0.72, 0.81, "Each line pairs one sample", color=SUB, va="center", fontsize=10.5)
    for j, (name, a, b) in enumerate(
        [("Before local smoothing", "log", "magic"), ("After local smoothing", "local", "both")]
    ):
        ax = fig.add_axes([0.212 + j * 0.398, 0.208, 0.36, 0.51])
        ax.set_title(name, color=INK, fontsize=13, weight="bold", pad=9)
        ax.set(xlim=(0, 0.31), ylim=(-0.6, 5.6), yticks=[], xticks=np.arange(0, 0.31, 0.05))
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(length=0, labelsize=10, pad=7, colors=SUB)
        ax.grid(axis="x", color=LINE, lw=0.85)
        ax.spines[:].set_visible(False)
        ax.axhline(2.5, color="#c6d4da", lw=1)
        for idx, (p, n) in enumerate(product(PANELS, SIZES)):
            yy = 5 - idx
            if j == 0:
                ax.text(
                    -0.04,
                    yy,
                    f"{n:,} cells",
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=11,
                    color=SUB,
                )
                if n == 2200:
                    ax.text(
                        -0.355,
                        yy,
                        f"{p}\ngenes",
                        ha="center",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                        fontsize=13,
                        color=INK,
                        weight="bold",
                    )
            for ix, (_, row) in enumerate(f.loc[(p, n)].iterrows()):
                y = yy + 0.18 * (1 - ix)
                ax.plot([row[a], row[b]], [y, y], color="#82b5b1", lw=1.7)
                ax.scatter(row[a], y, s=45, color="white", edgecolors=TEAL, lw=1.3, zorder=4)
                ax.scatter(row[b], y, s=42, color=TEAL, lw=0, zorder=4)
    fig.text(
        0.58,
        0.122,
        "Share of within-library marker variation explained by the three coordinates",
        ha="center",
        fontsize=12,
        color=INK,
    )
    fig.text(
        0.045,
        0.062,
        "We fit S and G2/M expression separately and average their explained fractions. Each fit uses all sampled cells from those three days.",
        color=SUB,
        fontsize=10.1,
    )
    fig.text(
        0.045,
        0.032,
        "This describes marker association within the same cells. It cannot establish whether the most persistent loop is the cell cycle.",
        color=SUB,
        fontsize=10.1,
    )
    DIR.mkdir(exist_ok=True)
    fig.savefig(DIR / "marker-association.png", dpi=165)
    plt.close(fig)


def comparison():
    summary = pd.read_csv(OUT / "summary.csv")
    values = pd.read_csv(OUT / "medians.csv")
    fig = plt.figure(figsize=(14.4, 12), facecolor="white")
    fig.text(0.034, 0.951, "Androgen response against matched gene sets", fontsize=21, color=INK, weight="bold")
    fig.text(
        0.035,
        0.917,
        "All 11 stages    ·    Each point is the median ring score over three paired samples. A higher score means one loop stands out more.",
        fontsize=12,
        color=SUB,
    )
    for x, label, marker, col in [
        (0.035, "Androgen response", "D", ACCENT),
        (0.227, "99 matched gene sets", "o", SLATE),
    ]:
        fig.add_artist(
            Line2D([x + 0.007], [0.883], transform=fig.transFigure, ls="none", marker=marker, mfc=col, mec=col, ms=7)
        )
        fig.text(x + 0.021, 0.883, label, fontsize=11.5, color=INK, va="center")
    fig.text(
        0.6,
        0.883,
        "Angular distances from intact use the original fitted coordinate.",
        fontsize=11,
        color=SUB,
        va="center",
    )
    left = 0.272
    width = 0.339
    ax = fig.add_axes([left, 0.126, width, 0.694])
    maxx = np.ceil(values.ring.max() * 10) / 10
    ax.set(xlim=(-0.008, maxx + 0.012), ylim=(-0.6, 23.6), yticks=[], xticks=np.arange(0, maxx + 0.01, 0.1))
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=LINE, lw=0.9)
    ax.tick_params(length=0, pad=6, labelsize=10.5, colors=SUB)
    ax.set_xlabel("Median ring score", color=INK, fontsize=11.5, labelpad=6)
    headers = [
        (0.036, "Genes"),
        (0.103, "Cells"),
        (0.20, "Preprocessing"),
        (0.44, "Ring score"),
        (0.652, "Target"),
        (0.723, "Controls\n≥ target"),
        (0.8, "Stage\norder"),
        (0.877, "Cast\nday 28"),
        (0.949, "Regen\nday 28"),
    ]
    for x, title in headers:
        fig.text(x, 0.842, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)

    def rowtext(x, y, s, bold=False, color=INK, align="center"):
        ax.text(
            (x - left) / width,
            y,
            s,
            transform=ax.get_yaxis_transform(),
            ha=align,
            va="center",
            color=color,
            fontsize=10.5,
            weight="bold" if bold else "normal",
        )

    rng = np.random.default_rng(49001)
    rows = list(product(PANELS, SIZES, PIPES))
    for i, (p, n, m) in enumerate(rows):
        yy = 23 - i
        if i % 12 == 0:
            rowtext(0.036, yy - 5.5, str(p), True)
        if i % 4 == 0:
            rowtext(0.101, yy - 1.5, f"{n:,}", True)
            if i:
                line_y = 0.126 + 0.694 * (yy + 0.5 + 0.6) / 24.2
                fig.add_artist(
                    Line2D(
                        [0.018 if i == 12 else 0.074, 0.977],
                        [line_y, line_y],
                        transform=fig.transFigure,
                        color="#bdd0da" if i == 12 else LINE,
                        lw=1.25 if i == 12 else 0.8,
                    )
                )
        rowtext(0.143, yy, NAMES[m], False, color=SUB if m == "log" else INK, align="left")
        r = summary[(summary.genes == p) & (summary.cells == n) & (summary.pipeline == m)].iloc[0]
        controls = values[(values.genes == p) & (values.cells == n) & (values.pipeline == m) & (values.control > 0)]
        ax.scatter(controls.ring, yy + rng.uniform(-0.236, 0.236, len(controls)), s=11, c=SLATE, alpha=0.50, lw=0)
        ax.scatter(r.ring, yy, marker="D", color=ACCENT, s=53, edgecolors="white", lw=0.8, zorder=4)
        rowtext(0.652, yy, f"{r.ring:.3f}", True, ACCENT)
        rowtext(0.723, yy, f"{r.null_ge}/99")
        rowtext(0.8, yy, f"{r.native:.1%}")
        rowtext(0.877, yy, f"{r.native_c28_deg:.0f}°")
        rowtext(0.949, yy, f"{r.native_r28_deg:.0f}°")
    fig.text(
        0.035,
        0.057,
        "Controls ≥ target counts matched sets with an equal or higher score. Stage order is the median share of 165 stage triples in chronological circular order.",
        color=SUB,
        fontsize=10.8,
    )
    fig.text(
        0.035,
        0.030,
        "0° means the stage is centred at intact. 180° is the opposite side of the circle. A return toward intact requires a smaller distance after regeneration.",
        color=SUB,
        fontsize=10.8,
    )
    fig.savefig(DIR / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    marker_view(pd.read_csv(OUT / "observed.csv"))
    comparison()
