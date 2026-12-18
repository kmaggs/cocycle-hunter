"""Paired views of androgen-response point clouds and circular coordinates."""

import argparse
from itertools import product

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .androgen import DRAWS
from .androgen_grid import PIPES, file_for
from .androgen_phase import PHASES, key_for
from .androgen_stages import OUT, PANELS, SIZES
from .cycle_plot import INK, PAL, SUB
from .early_hvg_plot import ACCENT, LINE, diagram
from .preview import project

NAMES = {"log": "Log PCs", "local": "Local PCA", "magic": "Global MAGIC", "both": "MAGIC + local PCA"}
COLORS = np.array(["#6851a3", "#bb5310", "#008984", "#1e60a1"])
GROUPS = ["Intact", "Castration", "Regen days 1–3", "Regen days 7–28"]
DIR = OUT / "figures"


def treatment(stage):
    return COLORS[np.select([stage == 0, stage < 5, stage <= 7], [0, 1, 2], default=3)]


def cloud_data(panel, draw, n, pipe):
    key = key_for(panel, draw, n, pipe)
    if (OUT / "geometry.npz").exists():
        with np.load(OUT / "geometry.npz") as f:
            return tuple(f[key + "_" + which] for which in ["xyz", "h", "trace", "ring"])
    layer, state = PIPES[pipe]
    with np.load(file_for(panel, draw, n, layer, 0)) as a, np.load(PHASES / (key + ".npz")) as p:
        return a[state], a[state + "_h"], p["trace"], a[state + "_ring"]


def key(fig, marker=False):
    if marker:
        fig.text(0.546, 0.957, "Higher G2/M", ha="left", color="#ce4816", fontsize=11)
        color = fig.add_axes([0.635, 0.956, 0.157, 0.012])
        color.imshow(np.linspace(-1, 1, 256)[None, :], aspect="auto", cmap=PAL)
        color.axis("off")
        fig.text(0.806, 0.957, "Higher S", ha="left", color="#006ba2", fontsize=11)
    else:
        for x, name, col in zip([0.536, 0.611, 0.724, 0.859], GROUPS, COLORS, strict=True):
            fig.add_artist(
                Line2D([x], [0.962], transform=fig.transFigure, marker="o", ms=7, color=col, linestyle="none")
            )
            fig.text(x + 0.010, 0.962, name, va="center", color=INK, fontsize=10.5)


def clouds(draw, n, marker=False):
    ix = DRAWS.index(draw)
    with np.load(OUT / "design.npz") as a:
        stage = a["stage"][ix, :n]
        signal = a["s"][ix, :n] - a["g2m"][ix, :n]
    colors = PAL(np.clip(0.5 + signal / 0.5, 0, 1)) if marker else treatment(stage)
    fig = plt.figure(figsize=(15.0, 10.1), facecolor="white")
    fig.text(0.028, 0.947, "Androgen response across 11 stages", fontsize=21, weight="bold", color=INK)
    fig.text(
        0.029, 0.91, f"{n:,} cells   ·   Sample {ix + 1} of 3   ·   {n // 22} cells per library", fontsize=12, color=SUB
    )
    key(fig, marker)
    fig.text(
        0.529, 0.91, "Red line and diamond mark the longest-lived loop and its persistence.", fontsize=11, color=SUB
    )
    xs = [0.185, 0.412, 0.639, 0.866]
    for x, pipe in zip(xs, PIPES, strict=True):
        fig.text(x, 0.856, NAMES[pipe], ha="center", fontsize=14, color=INK, weight="bold")
    for p, top in zip(PANELS, [0.84, 0.442], strict=True):
        fig.add_artist(Line2D([0.025, 0.975], [top, top], transform=fig.transFigure, lw=1, color=LINE))
        fig.text(0.022, top - 0.096, str(p), fontsize=20, color=INK, weight="bold")
        fig.text(0.022, top - 0.12, "genes", fontsize=11, color=SUB)
        parts = [cloud_data(p, draw, n, method) for method in PIPES]
        limit = np.ceil(max(h.max() for _, h, _, _ in parts) * 2.10) / 2
        for x, (raw, h, trace, score) in zip(xs, parts, strict=True):
            view = project(raw)
            ax = fig.add_axes([x - 0.106, top - 0.194, 0.212, 0.18])
            order = np.argsort(view[:, 2])
            ax.scatter(*view[order, :2].T, c=colors[order], s=7 if n > 2000 else 10, lw=0, alpha=0.61)
            tt = view[np.r_[trace, trace[0]]]
            ax.plot(*tt[:, :2].T, color="white", lw=2.4)
            ax.plot(*tt[:, :2].T, color=ACCENT, lw=1.35)
            ax.set_aspect("equal")
            ax.margins(0.04)
            ax.axis("off")
            diagram(fig.add_axes([x - 0.090, top - 0.344, 0.085, 0.126]), h, limit)
            fig.text(x + 0.052, top - 0.258, "Ring score", ha="center", fontsize=10.5, color=SUB)
            fig.text(x + 0.052, top - 0.291, f"{float(score):.3f}", ha="center", fontsize=16, color=INK, weight="bold")
    fig.add_artist(Line2D([0.025, 0.975], [0.046, 0.046], transform=fig.transFigure, lw=1, color=LINE))
    fig.text(
        0.028,
        0.017,
        "PC1–3 use a common viewing angle and fit each cloud to its frame. Birth and death scales match within rows. Higher ring scores indicate a more prominent loop.",
        fontsize=10.4,
        color=SUB,
    )
    DIR.mkdir(exist_ok=True)
    fig.savefig(DIR / f"{'markers' if marker else 'clouds'}-{draw}-{n}.png", dpi=150)
    plt.close(fig)


def day_plot(draw, n):
    from .androgen_readout import chronology

    j = DRAWS.index(draw)
    labels = [
        "Intact",
        "Cast day 1",
        "Cast day 7",
        "Cast day 14",
        "Cast day 28",
        "Regen day 1",
        "Regen day 2",
        "Regen day 3",
        "Regen day 7",
        "Regen day 14",
        "Regen day 28",
    ]
    fig = plt.figure(figsize=(15, 10), facecolor="white")
    fig.text(0.03, 0.947, "Androgen coordinate by collection day", color=INK, weight="bold", fontsize=21)
    fig.text(
        0.03,
        0.907,
        f"{n:,} cells   ·   Sample {j + 1} of 3   ·   Ticks mark circular means. Faint dots beyond 0 and 1 repeat the ends of the circle.",
        color=SUB,
        fontsize=12,
    )
    key(fig)
    with np.load(OUT / "design.npz") as g:
        stage = g["stage"][j, :n]
        lib = g["library"][j, :n]
    colors = treatment(stage)
    y = 10 - stage + np.random.default_rng([draw, n]).uniform(-0.3, 0.3, n)
    for r, p in enumerate(PANELS):
        top = 0.815 - r * 0.37
        fig.text(0.026, top + 0.012, f"{p} genes", fontsize=13, weight="bold", color=INK)
        for k, pipe in enumerate(PIPES):
            label = key_for(p, draw, n, pipe)
            if (OUT / "geometry.npz").exists():
                with np.load(OUT / "geometry.npz") as gg:
                    phi = gg[label + "_phase"]
            else:
                with np.load(PHASES / (label + ".npz")) as gg:
                    phi = gg["phase"]
            scores, stage_rows = chronology(phi, stage, lib, "native")
            center = stage_rows[0]["mean"]
            angle = ((phi - center) * scores["native_sign"]) % 1
            supported = np.isfinite(angle).sum()
            means = np.array([v["oriented"] for v in stage_rows[:11]])
            x = 0.105 + 0.219 * k
            if r == 0:
                fig.text(x + 0.103, 0.86, NAMES[pipe], color=INK, ha="center", fontsize=14, weight="bold")
            fig.text(
                x + 0.103,
                top + 0.012,
                f"{scores['native']:.1%} ordered   ·   {supported:,} cells",
                fontsize=11,
                color=INK,
                ha="center",
            )
            ax = fig.add_axes([x, top - 0.3, 0.207, 0.3])
            ax.axvspan(-0.15, 0, color="#f1f5f7", lw=0, zorder=-5)
            ax.axvspan(1, 1.15, color="#f1f5f7", lw=0, zorder=-5)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", lw=0.75, color="#d2dfe6")
            ax.grid(axis="y", lw=0.45, color=LINE)
            for h in [9.5, 5.5, 2.5]:
                ax.axhline(h, color=LINE, lw=1, zorder=-1)
            ax.set(
                xlim=(-0.15, 1.15),
                ylim=(-0.48, 10.48),
                xticks=[0, 0.25, 0.5, 0.75, 1],
                xticklabels=["0", "¼", "½", "¾", "1"],
                yticks=np.arange(11)[::-1],
                yticklabels=labels if not k else [],
            )
            ax.tick_params(colors=SUB, length=0, pad=4, labelsize=10)
            for shift in [-1, 1, 0]:
                v = angle + shift
                keep = (v >= -0.15) & (v <= 1.15)
                ax.scatter(
                    v[keep], y[keep], s=4.5 if n > 2000 else 7, alpha=0.14 if shift else 0.49, c=colors[keep], lw=0
                )
                inside = (means + shift >= -0.15) & (means + shift <= 1.15)
                for w, col in [(4.2, "white"), (2.1, INK)]:
                    ax.plot(
                        (means + shift)[inside],
                        np.arange(10, -1, -1)[inside],
                        ls="none",
                        marker="|",
                        ms=13,
                        mew=w,
                        color=col,
                        alpha=0.27 if shift else 1,
                        zorder=5,
                    )
    fig.text(
        0.54,
        0.071,
        "cHunter coordinate in turns   ·   Intact mean at 0   ·   One orientation per fit",
        ha="center",
        color=INK,
        fontsize=12,
    )
    fig.text(
        0.03,
        0.024,
        "Ordered = share of 165 stage triples in chronological circular order. Only cells connected to the leading loop at its midpoint are shown.",
        fontsize=10.8,
        color=SUB,
    )
    DIR.mkdir(exist_ok=True)
    fig.savefig(DIR / f"days-{draw}-{n}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--draw", type=int, choices=DRAWS)
    cli.add_argument("--cells", type=int, choices=SIZES)
    args = cli.parse_args()
    for d, size in product([args.draw] if args.draw else DRAWS, [args.cells] if args.cells else SIZES):
        for phase_marker in [False, True]:
            clouds(d, size, phase_marker)
        day_plot(d, size)
