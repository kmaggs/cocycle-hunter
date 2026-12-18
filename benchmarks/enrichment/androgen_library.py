"""Post-hoc inspection of two recurring stage swaps. No phases are refitted here."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

from .androgen_stages import OUT, SIZES
from .androgen_views import DIR, NAMES
from .cycle_plot import INK, SUB
from .early_hvg_plot import LINE


def gaps():
    f = pd.read_csv(OUT / "stages.csv", float_precision="round_trip")
    keys = ["genes", "cells", "draw", "pipeline", "library"]
    x = f[f.scale == "native"].pivot(index=keys, columns="label", values="oriented")
    result = pd.DataFrame(index=x.index)
    for a, b in [("C1", "C7"), ("Intact", "R28")]:
        result[f"{b}_minus_{a}_deg"] = ((x[b] - x[a] + 0.5) % 1 - 0.5) * 360
    result.to_csv(OUT / "angle_gaps.csv")
    return result.reset_index()


def plot(f):
    f = f[(f.genes == 29) & (f.pipeline != "log")]
    fig = plt.figure(figsize=(12.7, 7.9), facecolor="white")
    fig.text(0.035, 0.934, "Two places where the 29-gene stage order changes", weight="bold", size=19.5, color=INK)
    fig.text(
        0.036,
        0.887,
        "Each point shows the shortest signed angle between two stage means. Positive angles follow the pooled direction.",
        size=11.2,
        color=SUB,
    )
    colors = ["#254f85", "#088677", "#b45515"]
    marks = ["o", "s", "^"]
    for i, n in enumerate(SIZES):
        x = 0.237 + i * 0.174
        fig.add_artist(
            Line2D([x], [0.827], transform=fig.transFigure, marker=marks[i], ms=7, ls="none", color=colors[i])
        )
        fig.text(x + 0.014, 0.827, f"{n:,} cells", color=INK, va="center", size=11)
    fig.text(0.746, 0.827, "Three draws per size", color=SUB, va="center", size=11)
    methods = ["local", "magic", "both"]
    for row, (key, title, xlim, ticks) in enumerate(
        [
            ("C7_minus_C1_deg", "Castration day 7 minus day 1", (-109, 52), [-90, -60, -30, 0, 30]),
            ("R28_minus_Intact_deg", "Regeneration day 28 minus intact", (-6, 21), [-5, 0, 5, 10, 15, 20]),
        ]
    ):
        top = 0.764 - 0.354 * row
        fig.text(0.036, top, title, color=INK, size=13, weight="bold")
        for lib, name in enumerate(["Pooled", "Library 1 at each stage", "Library 2 at each stage"]):
            ax = fig.add_axes([0.185 + 0.27 * lib, top - 0.253, 0.243, 0.19])
            ax.set_title(name, pad=7, color=SUB, size=10.6)
            ax.set(xlim=xlim, ylim=(-0.53, 2.53), xticks=ticks, yticks=[2, 1, 0])
            ax.set_yticklabels([NAMES[k] for k in methods] if not lib else [])
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}°"))
            ax.tick_params(length=0, labelsize=10, pad=5, colors=SUB)
            ax.spines[:].set_visible(False)
            ax.grid(axis="x", color=LINE, zorder=0)
            ax.axvline(0, lw=1.3, color=INK, zorder=1)
            for y in [0.5, 1.5]:
                ax.axhline(y, lw=0.75, color=LINE)
            for j, pipe in enumerate(methods):
                for i, n in enumerate(SIZES):
                    v = f[(f.library == lib) & (f.pipeline == pipe) & (f.cells == n)].sort_values("draw")[key]
                    assert len(v) == 3 and v.between(*xlim).all()
                    ax.scatter(
                        v,
                        2 - j + (1 - i) * 0.245 + np.array([0.055, 0, -0.055]),
                        color=colors[i],
                        marker=marks[i],
                        alpha=0.82,
                        s=30,
                        lw=0,
                        zorder=3,
                    )
    fig.text(
        0.036,
        0.070,
        "The two library numbers identify different samples at each stage. They do not track the same animal through time.",
        color=SUB,
        size=10.4,
    )
    fig.text(
        0.036,
        0.035,
        "A small positive angle after regeneration puts day 28 just beyond intact on the circle. The order score still counts it as a swap.",
        color=SUB,
        size=10.4,
    )
    DIR.mkdir(exist_ok=True)
    fig.savefig(DIR / "library-gaps.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    plot(gaps())
