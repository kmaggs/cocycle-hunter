"""Plot every matched score and compare the median and strongest controls with the targets."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .coverage import require
from .cycle_plot import INK, SUB
from .early_hvg_plot import ACCENT, LINE
from .early_null import OUT, SIZES, SOURCE, B
from .preview import project

DOT = "#57839d"
STAGES = ["#8e749d", "#dc8a28", "#1971b1", "#258769", "#bc5264"]


def swarm(x, width, diameter, observed):
    """Separate dots in the vertical direction only, measuring clearance in print points."""
    order = np.argsort(x, kind="stable")
    xs = x[order] * width
    ys = np.zeros_like(xs)
    for i, v in enumerate(xs):
        lo = np.searchsorted(xs, v - diameter)
        earlier = ys[lo:i]
        dx = v - xs[lo:i]
        height = np.sqrt(np.maximum(diameter**2 - dx**2, 0))
        # Keep plotted controls clear of the diamond at the observed value.
        near = abs(v - observed * width)
        exclusion = 6.8 + diameter / 2
        if near < exclusion:
            earlier = np.append(earlier, 0.0)
            height = np.append(height, np.sqrt(exclusion**2 - near**2))
        candidates = np.r_[0.0, earlier + height, earlier - height]
        for offset in candidates[np.argsort(abs(candidates), kind="stable")]:
            if np.all(abs(earlier - offset) >= height - 1e-8):
                ys[i] = offset
                break
    return ys[np.argsort(order)]


def scores_plot(scores):
    fig = plt.figure(figsize=(11.5, 5.4), facecolor="white")
    fig.text(0.034, 0.918, "Cell-cycle loops compared with matched genes", fontsize=18, color=INK, weight="bold")
    fig.text(
        0.035,
        0.856,
        "Early prostate regeneration    /    All 6,065 cells    /    PCA and local smoothing refitted for each gene set",
        fontsize=11.5,
        color=SUB,
    )
    for x, label, marker, color in [
        (0.041, "Cell-cycle set", "D", ACCENT),
        (0.247, f"{B} matched sets per row", "o", DOT),
    ]:
        fig.add_artist(Line2D([x], [0.768], color=color, ms=7, marker=marker, transform=fig.transFigure))
        fig.text(x + 0.015, 0.768, label, va="center", fontsize=11, color=INK)
    fig.text(
        0.918,
        0.773,
        "Matched scores\n≥ observed",
        fontsize=10.4,
        color=SUB,
        ha="center",
        va="center",
    )
    ax = fig.add_axes([0.168, 0.173, 0.668, 0.54])
    xlim = (-0.006, np.ceil((scores.after_ring.max() + 0.027) * 20) / 20)
    ax.set(xlim=xlim, ylim=(-0.5, 2.5), yticks=[])
    ticks = np.arange(0, xlim[1] + 0.001, 0.05)
    ax.set_xticks(ticks, labels=[f"{v:.2f}" for v in ticks])
    ax.tick_params(axis="x", length=0, pad=6, colors=SUB, labelsize=10)
    ax.set_xlabel("Ring score after local PCA smoothing", labelpad=10, color=INK, fontsize=11.5)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LINE, lw=0.75)
    width = fig.get_figwidth() * 0.668 * 72 / (xlim[1] - xlim[0])
    rowht = fig.get_figheight() * 0.54 * 72 / 3
    points = []
    for panel in SIZES:
        d = scores[scores.panel == panel].sort_values("draw")
        require(len(d) == B + 1 and d.draw.iloc[0] == 0, "Missing matches")
        points.append(d.after_ring.to_numpy())
    for radius in np.arange(5.6, 2.7, -0.15):
        spread = [swarm(row[1:], width, radius, row[0]) / rowht for row in points]
        if max(np.max(abs(a)) for a in spread) < 0.342:
            break
    require(max(np.max(abs(a)) for a in spread) < 0.395, "Too many overlapping scores")
    for i, ((panel, n), row, off) in enumerate(zip(SIZES.items(), points, spread, strict=True)):
        obs, other = row[0], row[1:]
        y = 2 - i
        ax.scatter(other, y + off, s=(radius - 0.55) ** 2, c=DOT, linewidths=0, alpha=0.86)
        ax.scatter(obs, y, s=79, c=ACCENT, marker="D", zorder=3, edgecolors="white", linewidths=1.1)
        ax.annotate(
            f"{obs:.3f}",
            (obs, y),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
            color=ACCENT,
            weight="bold",
            fontsize=11.5,
            zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.87, "pad": 0.6},
        )
        yy = 0.173 + 0.54 * (y + 0.5) / 3
        fig.text(0.035, yy + 0.012, panel, fontsize=12, color=INK, weight="bold", va="center")
        fig.text(0.035, yy - 0.034, f"{n} genes", fontsize=10.8, color=SUB, va="center")
        fig.text(
            0.918, yy, f"{np.sum(other >= obs)} / {B}", fontsize=13, color=INK, weight="bold", va="center", ha="center"
        )
    fig.savefig(OUT / "comparison.png", dpi=154)
    plt.close(fig)


def clouds_plot(scores):
    with np.load(SOURCE / "geometry.npz") as target, np.load(OUT / "examples.npz") as controls:
        stage = target["stage"]
        color = np.asarray(STAGES)[stage - 4]
        fig = plt.figure(figsize=(12.6, 10.4), facecolor="white")
        fig.text(0.04, 0.945, "What do the matched gene sets look like?", fontsize=20, weight="bold", color=INK)
        fig.text(
            0.04,
            0.91,
            "6,065 early-window cells    /    PC1–3 after smoothing    /    Same viewing angle and scale within each row",
            fontsize=12,
            color=SUB,
        )
        labels = ["Castration day 28", "Regen day 1", "Regen day 2", "Regen day 3", "Regen day 7"]
        for x, label, c in zip([0.05, 0.268, 0.454, 0.636, 0.814], labels, STAGES, strict=True):
            fig.add_artist(Line2D([x], [0.859], color=c, ms=7, marker="o", transform=fig.transFigure))
            fig.text(x + 0.014, 0.859, label, fontsize=10.5, va="center", color=INK)
        xs = [0.248, 0.54, 0.832]
        for i, title in enumerate(["Cell-cycle set", "Median matched score", "Highest matched score"]):
            fig.text(xs[i], 0.796, title, fontsize=13.3, weight="bold", color=INK, ha="center")
        for row, (name, n) in enumerate(SIZES.items()):
            y = 0.769 - row * 0.238
            fig.add_artist(Line2D([0.033, 0.971], [y, y], transform=fig.transFigure, color=LINE, lw=1.0))
            d = scores[scores.panel == name].set_index("draw")
            pts = [project(target[name + "_full_after"])]
            ids = [0]
            for label in ("median", "max"):
                pts.append(project(controls[name + "_" + label + "_after"]))
                ids.append(int(controls[name + "_" + label + "_draw"]))
            fig.text(0.022, y - 0.092, name, fontsize=12, color=INK, weight="bold")
            fig.text(0.022, y - 0.117, f"{n} genes", fontsize=10.5, color=SUB)
            ratio = (0.275 * fig.get_figwidth()) / (0.185 * fig.get_figheight())
            span = max(max(np.ptp(v[:, 0]), np.ptp(v[:, 1]) * ratio) for v in pts) * 0.54
            for xc, view, idx in zip(xs, pts, ids, strict=True):
                ax = fig.add_axes([xc - 0.1375, y - 0.191, 0.275, 0.185])
                ctr = (view[:, :2].min(0) + view[:, :2].max(0)) / 2
                order = np.argsort(view[:, 2])
                ax.scatter(*view[order, :2].T, s=6, lw=0, color=color[order], alpha=0.61)
                ax.set(xlim=ctr[0] + np.array([-1, 1]) * span, ylim=ctr[1] + np.array([-1, 1]) * span / ratio)
                ax.set_aspect("equal")
                ax.set_axis_off()
                fig.text(
                    xc,
                    y - 0.213,
                    f"Ring score {d.loc[idx, 'after_ring']:.3f}" + (f"   ·   Draw {idx}" if idx else ""),
                    ha="center",
                    fontsize=11,
                    color=INK,
                )
        fig.text(
            0.5,
            0.024,
            "Matched panels show the middle and highest ring scores among 99 random sets of the same size on the same cells.",
            fontsize=10.7,
            color=SUB,
            ha="center",
        )
        fig.savefig(OUT / "examples.png", dpi=145)
        plt.close(fig)


if __name__ == "__main__":
    data = pd.read_csv(OUT / "scores.csv", float_precision="round_trip")
    scores_plot(data)
    clouds_plot(data)
