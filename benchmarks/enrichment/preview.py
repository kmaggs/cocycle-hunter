"""Androgen pilot. Orthographic projection with a shared camera and full H1 diagrams."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .androgen import DRAWS, HERE

C = ["#563D94", "#bd5413", "#057e83"]
INK = "#15293a"
SUB = "#455c69"
LOOP = "#d44062"


def project(x):
    a, b = np.radians([-12, 12])
    u = np.cos(a) * x[:, 0] + np.sin(a) * x[:, 1]
    v = (-np.sin(a) * x[:, 0] + np.cos(a) * x[:, 1]) * np.cos(b) + np.sin(b) * x[:, 2]
    w = -(-np.sin(a) * x[:, 0] + np.cos(a) * x[:, 1]) * np.sin(b) + np.cos(b) * x[:, 2]
    return np.column_stack((u, v, w))


def show(draw):
    j = DRAWS.index(draw)
    with np.load(HERE / "reference.npz") as labels:
        stage = labels["stage"][j]
    with np.load(HERE / "fits/0000.npz") as data:
        keys = [f"{draw}_{lab}" for lab in ("before", "after")]
        clouds = [project(data["cloud_" + k]) for k in keys]
        diagrams = [data["h_" + k] for k in keys]
        scores = data["scores"][j]
    with np.load(HERE / "traces.npz") as paths:
        traces = [paths[k] for k in keys]
    color = np.array(C)[np.select([stage == 0, stage < 5], [0, 1], 2)]
    fig = plt.figure(figsize=(11.5, 9.5), facecolor="white")
    fig.text(0.055, 0.951, "Androgen Response", color=INK, fontsize=21, fontweight="bold")
    fig.text(
        0.055,
        0.913,
        f"Sample {j + 1} of 3   /   1,100 luminal cells   /   93 genes   /   identical camera and scale",
        fontsize=12.5,
        color=SUB,
    )
    for it, (x, name) in enumerate(zip([0.58, 0.684, 0.83], ["Intact", "Castration", "Regeneration"], strict=True)):
        fig.add_artist(Line2D([x], [0.958], transform=fig.transFigure, marker="o", ms=8, color=C[it], linestyle="none"))
        fig.text(x + 0.012, 0.958, name, va="center", fontsize=11.3, color=INK)
    allp = np.vstack(clouds)[:, :2]
    ctr = (allp.max(0) + allp.min(0)) / 2
    r = max(np.ptp(allp, 0)[0] / 2.0, np.ptp(allp, 0)[1] / 1.55) * 1.08
    pdmax = np.ceil(max(h.max() for h in diagrams) * 2.08) / 2
    for i, (p, h, score) in enumerate(zip(clouds, diagrams, scores, strict=True)):
        x = 0.045 + i * 0.487
        fig.text(
            x + 0.204,
            0.848,
            "PC1–3" if not i else "After local PCA smoothing",
            ha="center",
            fontsize=15,
            color=INK,
            fontweight="bold",
        )
        ax = fig.add_axes([x, 0.448, 0.42, 0.392])
        order = np.argsort(p[:, 2])
        ax.set_aspect("equal")
        ax.scatter(*p[order, :2].T, s=14, c=color[order], alpha=0.64, edgecolors="none")
        points = p[np.r_[traces[i], traces[i][0]], :2]
        ax.plot(*points.T, color="white", lw=2.9)
        ax.plot(*points.T, color=LOOP, lw=1.65)
        ax.set(xlim=ctr[0] + r * np.array([-1, 1]), ylim=ctr[1] + 0.775 * r * np.array([-1, 1]))
        ax.set_axis_off()
        basis = project(np.eye(3))
        x0, y0 = ctr + [-0.81 * r, -0.59 * r]
        for k, (u, v, _) in enumerate(basis):
            ax.plot([x0, x0 + u * r * 0.15], [y0, y0 + v * r * 0.15], color=SUB, lw=1)
            ax.text(
                x0 + u * r * 0.21 + [-0.01, -0.02, -0.095][k] * r,
                y0 + v * r * 0.21 + [0, 0.015, 0.01][k] * r,
                str(k + 1),
                fontsize=9,
                ha="center",
                va="center",
                color=SUB,
            )
        fig.text(x + 0.204, 0.418, f"Ring score   {score:.4f}", ha="center", fontsize=13.5, color=INK)
        ax = fig.add_axes([x + 0.096, 0.125, 0.232, 0.256])
        ax.plot([0, pdmax], [0, pdmax], lw=1, color="#97a8ad", ls="--")
        ax.scatter(*h.T, s=11, alpha=0.54, color="#3f649c", edgecolors="none")
        b, d = h[np.argmax(h[:, 1] - h[:, 0])]
        ax.plot([b, b], [b, d], color=LOOP, lw=1.4)
        ax.scatter([b], [d], marker="D", color=LOOP, s=46, zorder=5, edgecolors="white", lw=0.6)
        ax.set_aspect("equal")
        ax.set(xlim=(0, pdmax), ylim=(0, pdmax))
        ax.set_xlabel("Birth distance", color=SUB, fontsize=10)
        ax.set_ylabel("Death distance", color=SUB, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#97a8ad")
        ax.tick_params(colors=SUB, labelsize=9)
    fig.text(
        0.5,
        0.028,
        "The diamond marks the longest-lived loop. The red line above traces one path around it.",
        ha="center",
        fontsize=11.4,
        color=SUB,
    )
    fig.savefig(HERE / f"view-{draw}.png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    for seed in DRAWS:
        show(seed)
