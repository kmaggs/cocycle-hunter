"""Observed 600-cell points and persistence before and after the fixed 60-neighbour recipe."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..embedding_views import CYCLE, INK, MUTED
from ..phase_metrics import TAU
from ..storage import INPUTS
from . import confirmation, fresh, ring
from .gallery import FOLDER, legend
from .records import verify_scores

ORANGE = "#b84712"
BLUE = "#177499"
RULE = "#d9e3e8"
PANELS = ("shuffle", "arc", "cycle", "mixed")
LABELS = ("Shuffled genes", "Open gradient", "Genuine cycle", "Cycle + gradient")


def observations(seed, panel):
    if seed in fresh.DRAWS:
        with np.load(fresh.ARCHIVE / f"{seed}.npz") as ref:
            phase, gradient = ref["true"], ref["gradient"]
    else:
        name = ring.CONDITIONS[PANELS.index(panel)]
        with np.load(INPUTS / f"{name}_{seed}.truth.npz") as ref:
            phase, gradient = ref["phase"], ref["arc"]
    data = []
    for method in ("base", confirmation.STRONG):
        if seed in fresh.DRAWS:
            path = confirmation.path_for(seed, panel, method)
        else:
            path = ring.FOLDER / f"{name}_{seed}_{method}.npz"
        with np.load(path) as file:
            scores, h = verify_scores(file, ring.N + 1)
            x = file["xyz"]
        colors = (
            None
            if panel == "shuffle"
            else plt.get_cmap("viridis")(gradient)
            if panel in ("arc", "gradient_noise")
            else CYCLE(phase % TAU / TAU)
        )
        data.append((x, colors, h, scores))
    return data


def cloud(ax, x, colors, tilt=31, yaw=24):
    a, b = np.deg2rad([yaw, tilt])
    c, s, u, v = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    R = np.array([[c, s, 0], [-s * u, c * u, v], [s * v, -c * v, u]])
    coords = (x - x.mean(0)) @ R.T
    coords /= 1.05 * np.max(np.abs(coords[:, :2]))
    ii = np.argsort(coords[:, 2])
    ax.scatter(
        *coords[ii, :2].T,
        c=colors[ii] if colors is not None else "#577a91",
        s=9,
        alpha=0.76,
        linewidths=0,
        rasterized=True,
    )
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
    ax.set_axis_off()


def intervals(ax, h, limit):
    ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#95aebb")
    ax.set_axisbelow(True)
    ax.grid(True, lw=0.55, color="#e9edef")
    ax.tick_params(colors=MUTED, length=2, labelsize=8)
    ax.set_xticks(np.linspace(0, limit, 4))
    ax.set_yticks(np.linspace(0, limit, 4))
    ax.plot([0, limit], [0, limit], ls="--", lw=0.9, c="#86a0ad")
    ax.scatter(*h.T, color=BLUE, s=10, alpha=0.5, lw=0)
    if len(h):
        birth, death = h[np.argmax(h[:, 1] - h[:, 0])]
        ax.plot([birth, birth], [birth, death], ls="--", lw=1, c=ORANGE)
        ax.scatter(birth, death, s=37, marker="D", facecolor=ORANGE, edgecolor="white", lw=0.6, zorder=4, clip_on=False)
    ax.set_ylabel("Death", labelpad=1.5, fontsize=8.5, color=MUTED)
    ax.set_xlabel("Birth", labelpad=1, fontsize=8.5, color=MUTED)


def plate(seed, tag, *, caption=None):
    panels = list(PANELS)
    names = list(LABELS)
    if seed in fresh.DRAWS:
        panels.insert(2, "gradient_noise")
        names.insert(2, "Gradient + noise")
    scale = 4 / len(panels)
    fig = plt.figure(figsize=(13.8, 11.75 / scale), facecolor="white")

    def label(x, y, s, size=10, bold=False, c=INK, align="left"):
        fig.text(x, y, s, fontsize=size, weight="bold" if bold else "normal", horizontalalignment=align, color=c)

    def rule(y):
        fig.add_artist(Line2D([0.027, 0.975], [y, y], transform=fig.transFigure, lw=0.9, color=RULE))

    label(0.027, 0.959, "Can we detect a ring?", 18, True)
    source = "Independent draw" if seed in fresh.DRAWS else "Original draw"
    label(0.027, 0.934, caption or f"{source} {seed}    /    600 cells    /    Spliced counts", 10.2, c=MUTED)
    legend(fig)
    g = fig.add_axes([0.508, 0.95, 0.13, 0.009])
    g.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap="viridis", extent=(0, 1, 0, 1))
    g.set_xticks([0, 1], ["Low", "High"])
    g.tick_params(axis="x", colors=MUTED, labelsize=8, length=0)
    g.set_yticks([])
    g.spines[:].set_visible(False)
    label(0.508, 0.969, "Open gradient", 9, c=MUTED)
    rule(0.913)
    for x, title, description in [
        (0.356, "Original preprocessing", "Log counts per 10,000 and three PCs"),
        (0.764, "Count adjustment + local PCA", "Three PCs, 60 neighbours and six half steps"),
    ]:
        label(x, 0.886, title, 13, True, align="center")
        label(x, 0.867, description, 9.5, c=MUTED, align="center")
    examples = [observations(seed, p) for p in panels]
    limit = 3 * np.ceil(max(h.max() for group in examples for _, _, h, _ in group) * 1.04 / 3)
    for row, (name, group) in enumerate(zip(names, examples)):
        top = 0.853 - 0.187 * row * scale
        rule(top)
        mid = top - 0.097 * scale
        label(0.027, mid + 0.01, name, 10.8, True)
        label(
            0.027,
            mid - 0.009,
            "150 genes" if panels[row] in ("cycle", "arc", "shuffle") else "150 + 150 genes",
            9.2,
            c=MUTED,
        )
        for j, (xyz, colors, h, scores) in enumerate(group):
            left = 0.155 + j * 0.408
            cloud(fig.add_axes([left - 0.008, mid - 0.080 * scale, 0.136, 0.16 * scale]), xyz, colors)
            intervals(fig.add_axes([left + 0.148, mid - 0.058 * scale, 0.14, 0.14 * scale]), h, limit)
            p = ring.pvalue(scores)
            positive = p <= 0.05
            label(
                left + 0.296,
                mid + 0.012,
                "Ring call" if positive else "No call",
                10.5,
                True,
                ORANGE if positive else MUTED,
            )
            label(left + 0.296, mid - 0.009, f"p = {p:.2f}", 10.1)
    rule(0.105)
    lines = [
        "All 600 cells are shown. Clouds use equal scaling along their axes and are enlarged separately. Mixed cells are coloured by cycle phase. Shuffled cells have no phase.",
        "Each point in the diagram is a loop. Birth and death give the distances at which it appears and disappears. The orange diamond marks the longest lifetime (death − birth).",
        "The ring score rewards a long loop separated from shorter ones, relative to cloud diameter. The whole procedure is repeated on 99 independent within-gene shuffles.",
        "p = (1 + shuffles scoring at least as high as the observation) / 100. A call requires p ≤ 0.05. The open gradient checks how often noncyclic structure also triggers a call.",
    ]
    if seed in fresh.DRAWS:
        lines[0] = (
            "Every cloud contains the same 600 rows with equal scaling on its axes. Gradient + noise combines the intact open gradient with 150 independently shuffled cycle genes."
        )
        lines.append(
            "Colour represents the known phase on both cycle panels and the known gradient on both open panels. The fully shuffled panel has no phase or gradient."
        )
    for i, s in enumerate(lines):
        label(0.027, 0.081 - 0.019 * i * scale, s, 8.75, c=MUTED)
    FOLDER.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FOLDER / f"{tag}.{suffix}", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", type=int, nargs="*", default=[19001, 22001])
    for seed in parser.parse_args().seeds:
        plate(seed, f"ring-{seed}")
