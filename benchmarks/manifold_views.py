"""Matched orthographic PC projections and persistent H1 diagrams for the single smoothing pilot."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .embedding_views import CYCLE, INK, MUTED
from .manifold_smoothing import ARCHIVE, SOURCE
from .phase_metrics import TAU
from .storage import sha256


def load():
    meta = json.loads(ARCHIVE.with_suffix(".json").read_text())
    if meta["output_sha256"] != sha256(ARCHIVE) or meta["input_sha256"] != sha256(SOURCE):
        raise ValueError("Unexpected source data")
    with np.load(ARCHIVE) as pilot, np.load(SOURCE) as src:
        for k in ["true", "genes", "row_id"]:
            np.testing.assert_array_equal(src[k], pilot[k])
        np.testing.assert_array_equal(pilot["before"], src["pca"])
        return meta, dict(pilot)


def cloud(ax, xyz, true):
    """Isotropic 3D orthographic projection at the same angle, scale and origin for both panels."""
    yaw, tilt = np.deg2rad([24, 32])
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = np.cos(tilt), np.sin(tilt)
    rotation = np.array([[c, s, 0], [-s * u, c * u, v], [s * v, -c * v, u]])
    pos = np.einsum("ij,nj->ni", rotation, xyz)
    order = np.argsort(pos[:, 2])
    ax.scatter(
        *pos[order, :2].T,
        c=true[order] % TAU,
        cmap=CYCLE,
        vmin=0,
        vmax=TAU,
        s=8.2,
        alpha=0.76,
        linewidths=0,
        rasterized=True,
    )
    ax.set(xlim=(-10.4, 10.4), ylim=(-8.9, 8.9), aspect="equal")
    ax.set_axis_off()
    origin = np.array([-8.15, -7.0])
    for i, vec in enumerate(rotation[:2].T):
        end = origin + 2.5 * vec
        ax.annotate(
            "",
            xy=end,
            xytext=origin,
            arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.0, "shrinkA": 0, "shrinkB": 0},
        )
        offset = 0.77 * vec / np.linalg.norm(vec)
        where = end + offset
        ax.text(*where, f"PC{i + 1}", ha="center", va="center", fontsize=8, color=MUTED)
    ax.plot([6, 9], [-7.3, -7.3], color=MUTED, lw=1.6, solid_capstyle="butt")
    ax.text(7.5, -6.7, "3 PC units", fontsize=8, ha="center", color=MUTED)


def diagram(ax, d):
    interval = d[:, 1] - d[:, 0]
    first, second = np.argsort(interval)[-2:][::-1]
    b, e = d[first]
    ax.set(xlim=(0, 2.55), ylim=(0, 2.55), aspect="equal")
    ax.spines[["right", "top"]].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#9aabb5")
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    ax.set_xlabel("Birth", color=INK, fontsize=10)
    ax.set_ylabel("Death", color=INK, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(lw=0.55, color="#e7edef")
    ax.plot([0, 2.55], [0, 2.55], color="#8095a3", lw=0.8, ls=(0, (4, 3)))
    ax.scatter(*d.T, s=7.4, c="#276b91", alpha=0.39, lw=0, rasterized=True)
    ax.plot([b, b], [b, e], lw=1.2, color="#bb4914", ls="--")
    ax.scatter(*d[second], marker="o", s=99, lw=1.15, ec="#1d6280", fc="none", zorder=3)
    ax.scatter(1.32, 0.58, marker="o", s=39, lw=1.15, ec="#1d6280", fc="none", zorder=3)
    ax.scatter(b, e, marker="D", s=31, lw=0.8, ec="white", c="#c1490a", zorder=4)
    ax.annotate(
        f"Longest   {interval[first]:.3f}",
        (b, e),
        xytext=(0.09, 2.27),
        fontsize=10,
        color="#a43a0c",
        arrowprops={"arrowstyle": "-", "lw": 0.95, "color": "#c1490a", "shrinkB": 5},
        weight="bold",
    )
    for i, (label, value) in enumerate(
        [
            ("Next longest", f"{interval[second]:.3f}"),
            ("Ratio", f"{interval[first] / interval[second]:.2f}×"),
            ("H₁ intervals", f"{len(d):,}"),
        ]
    ):
        ax.text(1.40, 0.58 - 0.18 * i, label, color=MUTED, fontsize=9, va="center")
        ax.text(2.50, 0.58 - 0.18 * i, value, color=INK, ha="right", fontsize=9.5, weight="medium", va="center")


def draw():
    meta, data = load()
    fig = plt.figure(figsize=(10.6, 10.9), facecolor="white")
    fig.text(0.05, 0.957, "Isolated cycle  /  150 genes", color=INK, weight="bold", fontsize=19)
    fig.text(
        0.05,
        0.929,
        f"Draw {meta['draw']}   ·   3,000 cells   ·   Spliced RNA   ·   Fixed PC axes",
        color=MUTED,
        fontsize=10.4,
    )
    fig.text(0.677, 0.969, "Simulated phase", color=MUTED, fontsize=9.5)
    bar = fig.add_axes([0.677, 0.949, 0.27, 0.009])
    bar.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=CYCLE, extent=(0, 4, 0, 1))
    bar.set_xticks(range(5), ["0", "π/2", "π", "3π/2", "2π"])
    bar.tick_params(axis="x", colors=MUTED, labelsize=8.5, length=0)
    bar.set_yticks([])
    bar.spines[:].set_visible(False)
    fig.add_artist(Line2D([0.05, 0.95], [0.906, 0.906], transform=fig.transFigure, lw=0.9, c="#dbe3e7"))
    for i, (key, title) in enumerate([("before", "Before  ·  PC1–3"), ("after", "After  ·  One smoothing pass")]):
        mid = 0.268 + i * 0.473
        fig.text(mid, 0.872, title, ha="center", fontsize=13.5, weight="bold", color=INK)
        cloud(fig.add_axes([mid - 0.229, 0.481, 0.458, 0.384]), data[key], data["true"])
        diagram(fig.add_axes([mid - 0.163, 0.077, 0.326, 0.317]), data[key + "_h1"])
    fig.add_artist(Line2D([0.05, 0.95], [0.474, 0.474], transform=fig.transFigure, lw=0.9, c="#dbe3e7"))
    fig.text(0.05, 0.44, "H₁ persistence", weight="bold", color=INK, fontsize=14)
    fig.text(0.95, 0.44, "Vietoris–Rips   ·   Euclidean distance   ·   F₃", ha="right", color=MUTED, fontsize=10)
    fig.text(
        0.05,
        0.011,
        "Local weighted PCA   /   55 neighbours   /   One tangent direction   /   Half step in the normal plane",
        fontsize=9.4,
        color=MUTED,
    )
    for suffix in [".png", ".pdf"]:
        fig.savefig(ARCHIVE.with_suffix(suffix), dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    draw()
