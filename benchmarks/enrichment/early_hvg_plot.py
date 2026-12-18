"""Compare all cells and three matched subsamples with a common view per pair."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .cycle_plot import INK, PAL, SUB
from .early_hvg import COHORTS, OUT, SIZES
from .preview import project

ACCENT = "#c51c54"
LINE = "#d5e0e6"


def cloud(ax, view, signal, center, span):
    order = np.argsort(view[:, 2])
    full = len(order) > 500
    ax.scatter(
        *view[order, :2].T,
        c=signal[order],
        s=6 if full else 13,
        alpha=0.65 if full else 0.9,
        vmin=-0.25,
        vmax=0.25,
        cmap=PAL,
        edgecolors="none",
    )
    ax.set(xlim=center[0] + span * np.array([-1, 1]), ylim=center[1] + span * 0.77 * np.array([-1, 1]))
    ax.set_aspect("equal")
    ax.axis("off")


def triad(fig, yy):
    """Place the PC axes outside the projections to keep every cell visible."""
    a, b = 0.033, yy - 0.181
    for i, (u, v, _) in enumerate(project(np.eye(3))):
        fig.add_artist(Line2D([a, a + 0.022 * u], [b, b + 0.030 * v], transform=fig.transFigure, color=SUB, lw=1))
        fig.text(
            a + 0.032 * u + [-0.001, 0, -0.013][i],
            b + 0.043 * v + [0, 0.001, -0.002][i],
            f"PC{i + 1}",
            fontsize=8,
            color=SUB,
            ha="center",
            va="center",
        )


def diagram(ax, h, limit):
    ax.plot([0, limit], [0, limit], color="#8298a7", ls="--", lw=1)
    ax.scatter(*h.T, s=8, alpha=0.40, color="#385978", edgecolors="none")
    b, d = h[np.argmax(h[:, 1] - h[:, 0])]
    ax.plot([b, b], [b, d], lw=1.4, c=ACCENT)
    ax.scatter(b, d, marker="D", s=44, color=ACCENT, linewidth=0.7, edgecolor="white", zorder=5)
    ax.set_aspect("equal")
    ticks = np.linspace(0, limit, 3)
    ax.set(xlim=(0, limit), ylim=(0, limit), xticks=ticks, yticks=ticks)
    ax.set_xticklabels([f"{v:g}" for v in ticks])
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#8298a7")
    ax.tick_params(colors=SUB, labelsize=9, length=2)
    ax.set_xlabel("Birth", fontsize=10, color=SUB, labelpad=0)
    ax.set_ylabel("Death", fontsize=10, color=SUB, labelpad=1)


def overview(cohort):
    with np.load(OUT / "geometry.npz") as data:
        rows = data[cohort + "_rows"]
        sig = (data["s"] - data["g2m"])[rows]
        records = pd.read_csv(OUT / "scores.csv", dtype={"sample": str})
        fig = plt.figure(figsize=(14, 10.3), facecolor="white")
        fig.text(0.036, 0.949, "Cell cycle in early prostate regeneration", size=22, weight="bold", color=INK)
        small = "All 6,065 cells" if cohort == "full" else f"Balanced sample {COHORTS.index(cohort)}   ·   500 cells"
        fig.text(
            0.036,
            0.912,
            small + "   /   Log expression   /   Same camera and scale within each pair",
            size=12,
            color=SUB,
        )
        cb = fig.add_axes([0.735, 0.955, 0.213, 0.011])
        cb.imshow(np.linspace(-1, 1, 256)[None, :], cmap=PAL, aspect="auto")
        cb.axis("off")
        for x, label in zip([0.735, 0.842, 0.948], ["G2/M higher", "Equal", "S higher"], strict=True):
            fig.text(x, 0.932, label, ha="center", size=10, color=SUB)
        for i, caption in enumerate(["Before smoothing", "After local PCA smoothing"]):
            x = 0.078 + 0.46 * i
            fig.text(x, 0.853, caption, size=16, weight="bold", color=INK)
            fig.text(x + 0.361, 0.853, "H₁ persistence", ha="center", size=12, color=INK, weight="bold")
        fig.add_artist(Line2D([0.531, 0.531], [0.087, 0.88], color=LINE, lw=1))
        for r, (panel, g) in enumerate(SIZES.items()):
            yy = 0.831 - r * 0.25
            fig.add_artist(Line2D([0.024, 0.969], [yy, yy], color=LINE, lw=1))
            fig.text(0.016, yy - 0.090, panel, size=12, color=INK, weight="bold", ha="left")
            fig.text(0.016, yy - 0.113, f"{g} genes", size=11, color=SUB, ha="left")
            triad(fig, yy)
            keys = [f"{panel}_{cohort}_{s}" for s in ("before", "after")]
            ps = [project(data[key]) for key in keys]
            views = np.vstack(ps)[:, :2]
            center = (views.min(0) + views.max(0)) / 2
            span = 0.54 * max(np.ptp(views[:, 0]), np.ptp(views[:, 1]) / 0.77)
            limit = np.ceil(2.15 * max(data[k + "_h"].max() for k in keys)) / 2
            for i, (key, view) in enumerate(zip(keys, ps, strict=True)):
                x = 0.078 + 0.46 * i
                cloud(fig.add_axes([x, yy - 0.232, 0.268, 0.216]), view, sig, center, span)
                diagram(fig.add_axes([x + 0.301, yy - 0.201, 0.12, 0.161]), data[key + "_h"], limit)
                score = records[
                    (records.panel == panel) & (records["sample"] == cohort) & (records.state == key.split("_")[-1])
                ].ring.item()
                fig.text(x + 0.361, yy - 0.027, f"Ring score  {score:.3f}", ha="center", color=INK, fontsize=11)
        fig.text(
            0.035,
            0.042,
            "Colours compare S and G2/M markers excluded from all fits. Each diamond marks the loop with the longest lifetime (death − birth).",
            size=11.3,
            color=SUB,
        )
        fig.savefig(OUT / f"{cohort}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    for sample in COHORTS:
        overview(sample)
