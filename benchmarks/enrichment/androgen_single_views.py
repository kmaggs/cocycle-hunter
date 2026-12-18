"""Compare the same balanced samples under both expression transforms."""

import argparse
from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .androgen import DRAWS
from .androgen_grid import ARCHIVED, file_for
from .androgen_phase import key_for
from .androgen_readout import chronology
from .androgen_single import DESIGN, OUT, SINGLE
from .androgen_stages import PANELS, SIZES
from .androgen_views import key, treatment
from .cycle_plot import INK, SUB
from .early_hvg_plot import ACCENT, LINE, diagram
from .preview import project

DIRECTORY = OUT / "figures"
INPUTS = [("Single log", SINGLE), ("Archived two-step", ARCHIVED)]
SINGLE_COLOR = "#006e72"
ARCHIVE_COLOR = "#8a456d"


def geometry(study, p, d, n, pipe):
    """Load either a completed export or a completed observed fit while the grid runs."""
    name = key_for(p, d, n, pipe)
    archive = study.out / "geometry.npz"
    if archive.exists():
        with np.load(archive) as z:
            return tuple(z[f"{name}_{k}"] for k in ("xyz", "h", "ring", "trace", "phase"))
    layer, state = study.pipes[pipe]
    with np.load(file_for(p, d, n, layer, 0, study)) as z, np.load(study.cache / "phases" / (name + ".npz")) as a:
        return z[state], z[state + "_h"], z[state + "_ring"], a["trace"], a["phase"]


def clouds(p, d, pipe):
    j = DRAWS.index(d)
    with np.load(DESIGN) as z:
        stage = z["stage"][j]
        library = z["library"][j]
    colors = treatment(stage)
    fig = plt.figure(figsize=(14.4, 11.2), facecolor="white")
    title = "After local PCA" if pipe == "local" else "Before local PCA"
    fig.text(0.032, 0.945, f"Androgen response   /   {p} genes", color=INK, weight="bold", fontsize=21)
    fig.text(0.033, 0.904, f"{title}   ·   No MAGIC   ·   Sample {j + 1} of 3   ·   11 stages", color=SUB, fontsize=12)
    key(fig)
    fig.text(0.532, 0.911, "Red marks the longest-lived loop and its persistence.", color=SUB, fontsize=11.4)
    xs = [0.245, 0.536, 0.827]
    for x, n in zip(xs, SIZES, strict=True):
        fig.text(x, 0.85, f"{n:,} cells", ha="center", weight="bold", color=INK, fontsize=15.5)
        fig.text(x, 0.824, f"{n // 22} per library", ha="center", color=SUB, fontsize=10.6)
    for (label, study), top in zip(INPUTS, [0.807, 0.442], strict=True):
        fig.add_artist(Line2D([0.028, 0.968], [top, top], transform=fig.transFigure, color=LINE, lw=1))
        fig.text(
            0.036, top - 0.090, label.replace(" ", "\n"), va="center", ha="left", color=INK, weight="bold", fontsize=12
        )
        parts = [geometry(study, p, d, n, pipe) for n in SIZES]
        upper = np.ceil(max(r[1].max() for r in parts) * 2.12) / 2
        for x, n, (raw, h, score, trace, phase) in zip(xs, SIZES, parts, strict=True):
            view = project(raw)
            ax = fig.add_axes([x - 0.13, top - 0.185, 0.26, 0.174])
            idx = np.argsort(view[:, 2])
            ax.scatter(*view[idx, :2].T, c=colors[idx], s=6 if n > 2000 else 9, lw=0, alpha=0.61)
            path = view[np.r_[trace, trace[0]]]
            ax.plot(*path[:, :2].T, lw=2.6, color="white")
            ax.plot(*path[:, :2].T, lw=1.3, color=ACCENT)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.margins(0.028)
            diagram(fig.add_axes([x - 0.103, top - 0.311, 0.087, 0.112]), h, upper)
            order = chronology(phase, stage[:n], library[:n], "native")[0]["native"]
            for i, (name, txt) in enumerate([("Ring score", f"{float(score):.3f}"), ("Stage order", f"{order:.1%}")]):
                yy = top - 0.21 - 0.061 * i
                fig.text(x + 0.058, yy, name, ha="center", color=SUB, fontsize=10.6)
                fig.text(x + 0.058, yy - 0.028, txt, ha="center", color=INK, weight="bold", fontsize=14)
    fig.add_artist(Line2D([0.028, 0.968], [0.077, 0.077], transform=fig.transFigure, color=LINE, lw=1))
    fig.text(
        0.032,
        0.046,
        "Higher ring scores mean a more prominent loop. Stage order is the share of 165 stage triples in chronological circular order.",
        color=SUB,
        fontsize=10.7,
    )
    fig.text(
        0.032,
        0.020,
        "Each cloud shows PC1–3 at a common viewing angle, with its own scale. Diagram axes match across sample sizes within each row.",
        color=SUB,
        fontsize=10.7,
    )
    DIRECTORY.mkdir(exist_ok=True)
    fig.savefig(DIRECTORY / f"{pipe}-{p}-{d}.png", dpi=154)
    plt.close(fig)


def comparison():
    """Show all matched medians so the meaning of a larger raw score is visible."""

    def combine(filename):
        rows = []
        for label, study in INPUTS:
            t = pd.read_csv(study.out / filename, float_precision="round_trip")
            rows.append(t[t.pipeline.isin(SINGLE.pipes)].assign(transform=label))
        return pd.concat(rows, ignore_index=True)

    keys = ["genes", "cells", "transform"]
    summary = combine("summary.csv")
    summary.to_csv(OUT / "comparison.csv", index=False)
    table = summary[summary.pipeline == "local"].set_index(keys)
    med = combine("medians.csv")
    med = med[med.pipeline == "local"].set_index([*keys, "control"]).sort_index()
    fig = plt.figure(figsize=(13.3, 8.5), facecolor="white")
    fig.text(0.032, 0.93, "Androgen response compared with 99 matched gene sets", weight="bold", color=INK, fontsize=20)
    fig.text(
        0.033,
        0.883,
        "No MAGIC    ·    Six passes of local PCA    ·    Nearest 10% of cells    ·    Each point is a median across three balanced samples.",
        color=SUB,
        fontsize=11.6,
    )
    controls_color = "#728ba1"
    for xpos, name, mark, color in [
        (0.04, "Single log", "D", SINGLE_COLOR),
        (0.19, "Archived two-step", "D", ARCHIVE_COLOR),
        (0.40, "Matched control", "o", controls_color),
    ]:
        fig.add_artist(Line2D([xpos], [0.828], marker=mark, ms=7, transform=fig.transFigure, color=color, ls="none"))
        fig.text(xpos + 0.014, 0.828, name, va="center", color=INK, fontsize=11.3)
    fig.text(0.632, 0.828, "Both inputs use the same cells and gene lists.", va="center", fontsize=10.6, color=SUB)
    left, width = 0.286, 0.359
    ax = fig.add_axes([left, 0.187, width, 0.56])
    limit = np.ceil(10 * med.ring.max()) / 10
    ax.set(xlim=(-0.008, limit + 0.007), ylim=(-0.64, 11.64), xticks=np.arange(0, limit + 0.01, 0.1), yticks=[])
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=LINE, lw=0.8)
    ax.tick_params(length=0, pad=6, colors=SUB, labelsize=10)
    for x, title in [
        (0.042, "Genes"),
        (0.108, "Cells"),
        (0.206, "Expression"),
        (0.465, "Ring score"),
        (0.69, "Target"),
        (0.79, "Controls\n≥ target"),
        (0.879, "Stage\norder"),
        (0.954, "Nominal\np"),
    ]:
        fig.text(x, 0.775, title, color=INK, ha="center", va="center", fontsize=10.8, weight="bold")

    def label(x, y, s, bold=False, color=INK, align="center"):
        ax.text(
            (x - left) / width,
            y,
            s,
            ha=align,
            va="center",
            color=color,
            weight="bold" if bold else "normal",
            fontsize=10.9,
            transform=ax.get_yaxis_transform(),
        )

    offsets = np.random.default_rng(49001).uniform(-0.234, 0.234, 99)
    for i, (p, n, (name, _)) in enumerate(product(reversed(PANELS), SIZES, INPUTS)):
        y = 11 - i
        if not i % 6:
            label(0.042, y - 2.5, str(p), True)
        if not i % 2:
            label(0.108, y - 0.5, f"{n:,}", True)
            if i:
                h = 0.187 + 0.56 * (y + 0.5 + 0.64) / 12.28
                fig.add_artist(
                    Line2D(
                        [0.018 if i == 6 else 0.074, 0.985],
                        [h, h],
                        transform=fig.transFigure,
                        color="#acc1cd" if i == 6 else LINE,
                        lw=1.2 if i == 6 else 0.7,
                    )
                )
        values = med.loc[p, n, name].ring
        r = table.loc[p, n, name]
        np.testing.assert_allclose(values.loc[0], r.ring)
        assert len(values) == 100 and (values.loc[1:] >= r.ring).sum() == r.null_ge
        color = [SINGLE_COLOR, ARCHIVE_COLOR][i % 2]
        ax.scatter(values.loc[1:], y + offsets, color=controls_color, s=13, lw=0, alpha=0.52)
        ax.scatter(r.ring, y, color=color, s=73, edgecolor="white", lw=0.8, marker="D", zorder=4)
        label(0.145, y, name, False, color, "left")
        label(0.69, y, f"{r.ring:.3f}", True, color)
        label(0.79, y, f"{r.null_ge:.0f}/99")
        label(0.879, y, f"{r.native:.1%}")
        label(0.954, y, f"{r.p_nominal:.2f}")
    fig.text(
        0.033,
        0.104,
        "Higher ring scores mean a more prominent loop. Stage order is the fraction of 165 stage triples arranged in chronological order.",
        fontsize=10.5,
        color=SUB,
    )
    fig.text(
        0.033,
        0.066,
        "Controls ≥ target counts matched panels scoring at least as high. Nominal p is that count plus one, divided by 100.",
        fontsize=10.5,
        color=SUB,
    )
    fig.text(
        0.033,
        0.028,
        "The same 99 panels matched on the archived layer were reused throughout. These comparisons are exploratory.",
        fontsize=10.5,
        color=SUB,
    )
    DIRECTORY.mkdir(exist_ok=True)
    fig.savefig(DIRECTORY / "comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("view", nargs="?", choices=["example", "clouds", "comparison", "all"], default="all")
    args = cli.parse_args()
    if args.view == "example":
        clouds(93, DRAWS[0], "local")
    if args.view in ["all", "clouds"]:
        for panel, draw, pipe in product(PANELS, DRAWS, SINGLE.pipes):
            clouds(panel, draw, pipe)
    if args.view in ["all", "comparison"]:
        comparison()
