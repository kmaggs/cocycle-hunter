"""Linked static views of all cells and exact persistence pairs for the exploratory examples."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ..embedding import alignment, arc90
from ..embedding_views import CYCLE, INK, MUTED
from ..phase_metrics import TAU, circular_agreement
from ..storage import HERE, sha256
from .data import truth
from .run import path_for

FOLDER = HERE / "figures" / "pilot150"
PRIMARY = "gene_robustnb_normal_150_3"
ALTERNATIVE = "gene_robustnb_diff_binary_100_8_24"
STRONG = "gene_robustnb_normal_300_6"
DEFAULT = ["base", "gene_robustnb", PRIMARY, STRONG]
NAMES = {
    "base": "Original PCA",
    "gene_robustnb_normal_60_6": "Adjusted + local PCA",
    "gene_robustnb_mean_60_6": "Adjusted + local mean",
    "gene_robustnb": "Count adjustment",
    PRIMARY: "Adjusted + local PCA",
    STRONG: "Adjusted + stronger",
    "normal_150_3": "Local PCA only",
    "gene_robustnb_mean_150_3": "Adjusted + local mean",
    ALTERNATIVE: "Adjusted + diffusion",
}
DESCRIPTIONS = {
    "base": "Log counts per 10,000",
    "gene_robustnb_normal_60_6": "60 neighbours, 6 passes",
    "gene_robustnb_mean_60_6": "60 neighbours, 6 passes",
    "gene_robustnb": "NB residuals, then PCA",
    PRIMARY: "150 neighbours, 3 passes",
    STRONG: "300 neighbours, 6 passes",
    "normal_150_3": "150 neighbours, 3 passes",
    "gene_robustnb_mean_150_3": "150 neighbours, 3 passes",
    ALTERNATIVE: "3 of 24 modes shown",
}


def read(seed, method, condition="cycle"):
    path = path_for(seed, condition, method)
    r = json.loads(path.with_suffix(".json").read_text())
    if sha256(path) != r["sha256"] or (r["method"], r["seed"], r["condition"]) != (method, seed, condition):
        raise ValueError(path)
    with np.load(path) as source:
        return dict(source), r


def cloud(ax, x, colors, extent, tilt=29, yaw=24, continuous=False):
    yaw, tilt = np.deg2rad([yaw, tilt])
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = np.cos(tilt), np.sin(tilt)
    R = np.array([[c, s, 0], [-s * u, c * u, v], [s * v, -c * v, u]])
    X = np.einsum("ij,nj->ni", R, x[:, :3] - x[:, :3].mean(0)) / extent
    if np.max(abs(X[:, :2])) >= 1:
        raise ValueError("Clipped cells")
    ix = np.argsort(X[:, 2])
    ax.scatter(
        *X[ix, :2].T,
        c=colors[ix] if continuous else colors[ix] % TAU,
        cmap="viridis" if continuous else CYCLE,
        vmin=0,
        vmax=1 if continuous else TAU,
        alpha=0.71,
        s=5.4 if len(x) > 1000 else 10,
        linewidths=0,
        rasterized=True,
    )
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
    ax.set_axis_off()


def diagram(ax, diag, limit):
    if diag.max() > limit:
        raise ValueError("Clipped diagram")
    life = diag[:, 1] - diag[:, 0]
    i, j = np.argsort(life)[-2:][::-1]
    b, e = diag[i]
    ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal")
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#90a5b4")
    ax.tick_params(colors=MUTED, labelsize=8, length=2)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_axisbelow(True)
    ax.grid(lw=0.5, color="#e7edef")
    ax.plot([0, limit], [0, limit], ls="--", lw=0.9, color="#8095a3")
    ax.scatter(*diag.T, s=6.8, color="#176a8e", lw=0, alpha=0.38, rasterized=True)
    ax.plot([b, b], [b, e], ls="--", lw=1.05, color="#c1490a")
    ax.scatter(*diag[j], marker="o", facecolor="none", edgecolor="#145f7c", s=69, lw=1.1, zorder=4)
    ax.scatter(b, e, marker="D", color="#c1490a", edgecolor="white", s=29, lw=0.5, zorder=5, clip_on=False)
    ax.text(0.98, 0.19, "Lifetime ratio", transform=ax.transAxes, color=MUTED, ha="right", fontsize=8.7)
    ax.text(
        0.98,
        0.052,
        f"{life[i] / life[j]:.2f}×",
        transform=ax.transAxes,
        color=INK,
        ha="right",
        fontsize=14,
        weight="bold",
    )
    ax.set_xlabel("Birth", fontsize=9, color=MUTED, labelpad=1)


def legend(fig):
    b = fig.add_axes([0.71, 0.950, 0.258, 0.009])
    b.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=CYCLE, extent=(0, 4, 0, 1))
    b.set_xticks(range(5), ["0", "π/2", "π", "3π/2", "2π"])
    b.tick_params(axis="x", colors=MUTED, labelsize=8, length=0)
    b.set_yticks([])
    b.spines[:].set_visible(False)
    fig.text(0.71, 0.966, "Phase (radians)", fontsize=9.5, color=MUTED)


def plate(seed, tag, methods=DEFAULT):
    true = truth(seed)
    records = [read(seed, m) for m in methods]
    draw_plate(
        records,
        methods,
        true,
        tag,
        f"One isolated cycle   /   {seed}",
        "150 spliced genes    ·    3,000 cells    ·    All cells shown",
    )


def draw_plate(records, methods, true, tag, title, subtitle):
    n = len(methods)
    fig = plt.figure(figsize=(3.05 * n + 1.38, 10.25), facecolor="white")
    fig.text(0.027, 0.957, title, color=INK, weight="bold", fontsize=18)
    fig.text(0.027, 0.928, subtitle, color=MUTED, fontsize=10.5)
    legend(fig)
    for level in [0.905, 0.351]:
        fig.add_artist(Line2D([0.027, 0.974], [level, level], transform=fig.transFigure, lw=0.9, c="#dbe3e7"))
    width = 0.898 / n
    start = 0.087
    for y, label in [(0.727, "Simulated phase"), (0.489, "cHunter phase"), (0.214, "H₁ death")]:
        fig.text(0.039, y, label, rotation=90, color=MUTED, ha="center", va="center", fontsize=10, weight="bold")
    limit = np.ceil(max(row[0]["h1"].max() for row in records) * 1.035 * 2) / 2
    for j, ((a, r), method) in enumerate(zip(records, methods)):
        mid = start + (j + 0.5) * width
        fig.text(mid, 0.874, NAMES[method], ha="center", fontsize=12.5, weight="bold", color=INK)
        fig.text(mid, 0.852, DESCRIPTIONS[method], ha="center", fontsize=9.1, color=MUTED)
        sign, shift = alignment(a["phase"], true)
        phase = (sign * a["phase"] + shift) % TAU
        score = circular_agreement(phase, true, ranks=False)
        np.testing.assert_allclose(score, r["native"], atol=1e-10)
        xyz = a["xyz"]
        bound = np.linalg.norm(xyz[:, :3] - xyz[:, :3].mean(0), axis=1).max() * 1.025
        for y, cols in [(0.608, true), (0.374, phase)]:
            ax = fig.add_axes([mid - 0.49 * width, y, 0.98 * width, 0.231])
            cloud(ax, xyz, cols, bound)
        fig.text(
            mid,
            0.358,
            f"Agreement   {score:.3f}     ·     90% arc   {arc90(phase):.0f}°",
            ha="center",
            fontsize=9.3,
            color=INK,
        )
        diagram(fig.add_axes([mid - 0.455 * width, 0.113, 0.91 * width, 0.214]), a["h1"], limit)
    lines = [
        "Agreement is mean cosine agreement after one global rotation and optional reversal (1 is perfect). The 90% arc is the shortest arc containing 90% of fitted angles.",
        "H₁ points are loops. Lifetime = death − birth. The ratio divides the longest lifetime (orange diamond) by the second longest (blue ring).",
        "NB = negative binomial. Each cloud is fitted to its panel with equal scale along all three axes. The diagrams use a shared distance scale.",
    ]
    for i, t in enumerate(lines):
        fig.text(0.027, 0.056 - 0.019 * i, t, fontsize=8.45, color=MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(FOLDER / f"{tag}.{ext}", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plate(19001, "development")
