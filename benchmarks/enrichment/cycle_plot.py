"""Orthographic PC1–3 views, coloured by non-overlapping cell-cycle markers."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .cell_cycle import DRAWS, OUT, PANELS
from .preview import project

PAL = LinearSegmentedColormap.from_list("cycle", ["#ce4816", "#db955a", "#c0c8d0", "#4c9cbf", "#006ba2"])
INK = "#132940"
SUB = "#496272"


def show(panel):
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    fig.subplots_adjust(left=0.055, right=0.98, bottom=0.07, top=0.83, hspace=0.30, wspace=0.10)
    df = pd.read_csv(OUT / "scores.csv")
    with np.load(OUT / "geometry.npz") as f:
        fig.text(
            0.05,
            0.95,
            PANELS[panel] + "   /   " + str(len(f[panel + "_genes"])) + " genes",
            fontsize=20,
            color=INK,
            weight="bold",
        )
        fig.text(
            0.05,
            0.909,
            "Prostate luminal cells    ·    Early regeneration window    ·    500 cells per sample",
            fontsize=13,
            color=SUB,
        )
        for j, draw in enumerate(DRAWS):
            k = f"{panel}_{draw}_early"
            rows = f[k + "_rows"]
            signal = f[panel + "_s"][j, rows] - f[panel + "_g2m"][j, rows]
            pts = [project(f[k + "_" + state]) for state in ("before", "after")]
            data = np.concatenate(pts)
            center = (data[:, :2].max(0) + data[:, :2].min(0)) / 2
            rz = max(np.ptp(data[:, 0]), np.ptp(data[:, 1]) * 1.98) * 0.54
            for i, (p, state) in enumerate(zip(pts, ["before", "after"], strict=True)):
                ax = axes[j, i]
                order = np.argsort(p[:, 2])
                sc = ax.scatter(
                    p[order, 0], p[order, 1], c=signal[order], s=16, alpha=0.87, lw=0, cmap=PAL, vmin=-1.25, vmax=1.25
                )
                ax.set(xlim=center[0] + np.array([-1, 1]) * rz, ylim=center[1] + np.array([-1, 1]) * rz / 1.98)
                ax.set_aspect("equal")
                ax.axis("off")
                v = df[
                    (df.panel == panel) & (df.draw == draw) & (df.window == "early") & (df.state == state)
                ].ring.item()
                ax.text(
                    0.5,
                    1.04,
                    (["Before", "Smoothed"][i] + f"   ·   Ring score {v:.3f}"),
                    ha="center",
                    transform=ax.transAxes,
                    color=INK,
                    fontsize=12,
                )
                if i == 0:
                    ax.text(
                        -0.055,
                        0.5,
                        f"Sample {j + 1}",
                        rotation=90,
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        color=SUB,
                        fontsize=11,
                    )
    c = fig.colorbar(
        sc, cax=fig.add_axes([0.595, 0.953, 0.26, 0.014]), orientation="horizontal", ticks=[-1.25, 0, 1.25]
    )
    c.ax.set_xticklabels(["G2/M higher", "Equal", "S higher"])
    c.ax.tick_params(length=0, labelsize=10, colors=SUB)
    c.outline.set_visible(False)
    fig.text(
        0.5,
        0.025,
        "Colour compares average adjusted expression of S and G2/M markers excluded from each fit.",
        ha="center",
        fontsize=11,
        color=SUB,
    )
    fig.savefig(OUT / (panel + ".png"), dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    for name in PANELS:
        show(name)
