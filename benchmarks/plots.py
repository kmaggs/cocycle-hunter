"""Journal-width plots from the measured tables. No manual placement of data points."""

import argparse

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.special import i0

from .phase_metrics import TAU, rank_phase
from .regeneration import STAGES
from .statistics import bootstrap_means, triplet_signs, wrap
from .storage import HERE, OUT, WORK

METHODS = ("chunter", "pca", "velocycle", "scprisma")
LINEAR = ("pc1", "dpt")
NAMES = dict(zip(METHODS + LINEAR, ("cHunter", "PCA", "VeloCycle", "scPrisma", "PC1", "Diffusion")))
COLORS = dict(zip(METHODS + LINEAR, ("#00756D", "#586579", "#BA4E16", "#6952AA", "#586579", "#586579")))
INK = "#152B38"
HAIR = "#D9E0E4"
MUTED = "#536571"
COOL = "#1268A3"
WARM = "#B45231"
TEAL = "#00756D"
FIGURES = HERE / "figures"


def style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#ACBBC3",
            "axes.linewidth": 0.65,
            "axes.labelsize": 8,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.5,
            "xtick.major.size": 2.8,
            "ytick.major.size": 0,
            "xtick.major.width": 0.6,
            "axes.axisbelow": True,
            "lines.solid_capstyle": "round",
            "axes.unicode_minus": True,
            "legend.frameon": False,
            "legend.fontsize": 7.2,
            "legend.handletextpad": 0.35,
        }
    )


def finish(fig, folder, name, preview):
    if preview:
        fig.text(0.5, 0.004, "INCOMPLETE PREVIEW  /  available observations only", ha="center", color=WARM, fontsize=6)
    folder.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        folder / (name + ".pdf"), metadata={"Creator": "cHunter benchmark plots", "CreationDate": None, "ModDate": None}
    )
    fig.savefig(folder / (name + ".png"), dpi=220)
    plt.close(fig)


def head(fig, x, y, letter, title):
    fig.text(x, y, letter, weight="bold", fontsize=11.2, va="baseline")
    fig.text(x + 0.032, y, title, weight="bold", fontsize=9.1, va="baseline")


def guide(fig, x, y, labels, colors, markers=None):
    markers = markers or ["o"] * len(labels)
    handles = [
        Line2D([], [], marker=m, markersize=4.5, color=c, ls="none", label=l)
        for l, c, m in zip(labels, colors, markers)
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(x, y),
        ncol=len(handles),
        borderpad=0,
        handlelength=0.8,
        columnspacing=1.2,
        borderaxespad=0,
    )


def categorical(ax, labels, limits, xtitle, ticks=None):
    ax.grid(axis="x", color=HAIR, lw=0.55)
    ax.set_xlim(*limits)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", pad=5)
    ax.set_xlabel(xtitle, labelpad=3)
    if ticks is not None:
        ax.set_xticks(ticks)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    if limits[0] < 0 < limits[1]:
        ax.axvline(0, color="#8E9DA4", lw=0.8, ls=(0, (2, 2)), zorder=0)


def offsets(n, amount=0.16):
    # Display-only vertical displacement. A given input row has a fixed offset.
    return np.random.default_rng(101).permutation(np.linspace(-amount, amount, n)) if n > 1 else np.zeros(n)


def interval(ax, values, y, color, *, show=True, width=0.12, mode="mean", marker="o"):
    x = np.asarray(values, float)
    if not len(x):
        return
    if not np.isfinite(x).all():
        raise ValueError("Non-finite plot observations")
    if mode == "median":
        low, center, high = np.quantile(x, [0.25, 0.5, 0.75])
    elif mode == "range":
        low, center, high = x.min(), x.mean(), x.max()
    elif len(x) == 1:
        low = center = high = x[0]
    else:
        stats = bootstrap_means(x)
        low, center, high = stats["lower"], stats["mean"], stats["upper"]
    if show:
        ax.scatter(x, y + offsets(len(x), width), s=7, alpha=0.4, color=color, linewidths=0, zorder=2)
    ax.plot([low, high], [y, y], lw=1.8, color=color, zorder=3)
    ax.scatter(center, y, s=24, marker=marker, lw=0.7, edgecolor="white", facecolor=color, zorder=4)


def simulations(root, folder, preview):
    table = pd.read_csv(root / "simulation.csv")
    table = table[table.method.isin(METHODS)]
    ring = pd.read_csv(root / "ring_tests.csv")
    filtered = pd.read_csv(root / "filter.csv")
    labels = [NAMES[m] for m in METHODS]
    fig = plt.figure(figsize=(7.45, 7.45))
    cols = [0.012, 0.517]
    xs = [0.127, 0.628]
    width = 0.355
    for i, (a, b) in enumerate(
        [
            ("A", "Cycle recovery"),
            ("B", "Gradient leakage in the mixture"),
            ("C", "Sensitivity to phase spacing"),
            ("D", "Recurrent transcription model"),
            ("E", "Ring tests at the 5% level"),
            ("F", "Information retained after filtering"),
        ]
    ):
        head(fig, cols[i % 2], [0.963, 0.642, 0.32][i // 2], a, b)
    ax = fig.add_axes([xs[0], 0.745, width, 0.159])
    guide(fig, xs[0], 0.924, ["Isolated", "With gradient"], [COOL, WARM], ["o", "s"])
    categorical(ax, labels, (-0.025, 1.025), "Cell order agreement", [0, 0.25, 0.5, 0.75, 1])
    for i, m in enumerate(METHODS):
        for panel, dy, c, symbol in [("circle", -0.155, COOL, "o"), ("mixed", 0.155, WARM, "s")]:
            v = table[(table.method == m) & (table.panel == panel)].agreement
            interval(ax, v, i + dy, c, marker=symbol)
    ax = fig.add_axes([xs[1], 0.745, width, 0.159])
    fig.text(xs[1], 0.923, "Lower values indicate less leakage", color=MUTED, fontsize=7.4, va="center")
    mix = table[table.panel == "mixed"]
    categorical(
        ax,
        labels,
        (min(-0.04, mix.arc_gain.min() - 0.03), 1.025),
        "Fractional error reduction",
        [0, 0.25, 0.5, 0.75, 1],
    )
    for i, m in enumerate(METHODS):
        interval(ax, mix[mix.method == m].arc_gain, i, COLORS[m], width=0.2)

    ax = fig.add_axes([xs[0], 0.424, width, 0.159])
    guide(fig, xs[0] - 0.06, 0.605, labels, [COLORS[m] for m in METHODS])
    ax.set(xlim=(-0.025, 1.025), ylim=(-0.025, 1.025), xlabel="Rank agreement", ylabel="Native agreement")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.grid(True, color=HAIR, lw=0.5)
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color=MUTED, zorder=1)
    for m in METHODS:
        sub = mix[mix.method == m]
        ax.scatter(sub.agreement, sub.native, s=13, alpha=0.8, color=COLORS[m], lw=0.28, edgecolors="white", zorder=2)
    ax = fig.add_axes([xs[1], 0.424, width, 0.159])
    guide(fig, xs[1], 0.605, ["Cell order", "Gene peak order"], [COOL, WARM], ["o", "s"])
    categorical(ax, labels, (-0.025, 1.025), "Order agreement", [0, 0.25, 0.5, 0.75, 1])
    for i, m in enumerate(METHODS):
        sub = table[(table.method == m) & (table.panel == "switch")]
        interval(ax, sub.agreement, i - 0.155, COOL)
        interval(ax, sub.gene_agreement, i + 0.155, WARM, marker="s")

    ax = fig.add_axes([xs[0], 0.093, width, 0.17])
    guide(fig, xs[0], 0.282, ["600 cells", "3,000 cells"], [COOL, WARM], ["o", "s"])
    categorical(
        ax,
        ["Isolated", "Mixture", "Arc only", "Shuffled"],
        (-0.04, 1.08),
        "Fraction of draws with nominal P ≤ 0.05",
        [0, 0.25, 0.5, 0.75, 1],
    )
    for i, (small, full) in enumerate(
        [("circle_small", "circle"), ("mixed_small", "mixed"), ("arc", "arc_full"), ("shuffle", "shuffle_full")]
    ):
        for label, dy, c, shape in [(small, -0.165, COOL, "o"), (full, 0.165, WARM, "s")]:
            v = ring[ring.panel == label].p
            if not len(v):
                if preview:
                    continue
                raise ValueError("Missing topology controls")
            n = int((v <= 0.05).sum())
            ratio = n / len(v)
            ax.plot([0, ratio], [i + dy] * 2, color=c, lw=1.4)
            ax.scatter(ratio, i + dy, color=c, marker=shape, s=17, zorder=3, edgecolor="white", lw=0.4)
            before = ratio > 0.77
            ax.text(
                ratio + (-0.045 if before else 0.045),
                i + dy,
                f"{n}/{len(v)}",
                ha="right" if before else "left",
                va="center",
                color=INK,
                fontsize=6.9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
            )
    ax = fig.add_axes([0.655, 0.093, 0.328, 0.17])
    guide(fig, xs[1], 0.282, ["Gradient", "Cycle"], [COOL, WARM], ["o", "s"])
    names = ["Input", "scPrisma filter", "cHunter resid.", "PCA resid.", "VeloCycle resid.", "scPrisma resid."]
    cols = ["unfiltered", "scprisma_filter"] + [m + "_residual" for m in METHODS]
    stats = [
        (j, k, bootstrap_means(filtered[filtered.representation == name][metric]))
        for j, name in enumerate(cols)
        for k, metric in enumerate(["arc_gain", "cycle_gain"])
    ]
    extent = (
        min(-0.05, min(s["lower"] for _, _, s in stats) - 0.045),
        max(0.78, max(s["upper"] for _, _, s in stats) + 0.045),
    )
    categorical(ax, names, extent, "Cross-validated ridge gain")
    ax.tick_params(axis="y", labelsize=6.9)
    ax.axhline(1.5, lw=0.55, color=HAIR)
    for j, k, s in stats:
        y = j + [-0.16, 0.16][k]
        c = [COOL, WARM][k]
        ax.plot([s["lower"], s["upper"]], [y] * 2, lw=1.8, color=c)
        ax.scatter(s["mean"], y, s=17, marker=["o", "s"][k], color=c, edgecolor="white", lw=0.4, zorder=3)
    finish(fig, folder, "simulation", preview)


def joint(root, folder, preview):
    """Each dot pairs two orders for the same simulated cells and expression panel."""
    raw = pd.read_csv(root / "simulation.csv", float_precision="round_trip")
    counts = pd.read_csv(root / "mixture_joint.csv") if not preview else None
    table = raw[raw.panel == "mixed"]
    fig = plt.figure(figsize=(7.45, 4.85))
    guide(
        fig,
        0.10,
        0.965,
        ["Both favor cHunter", "Both favor comparator", "Split or tied"],
        [TEAL, WARM, MUTED],
        ["o", "s", "D"],
    )
    labels = [("pca", "PCA"), ("velocycle", "VeloCycle"), ("scprisma", "scPrisma"), ("scprisma_alpha", "scPrisma*")]
    axes = [
        ("A", "Circular ranks", "agreement", "arc_gain", 0.555),
        ("B", "Original spacing", "native", "arc_native", 0.133),
    ]
    for letter, title, x, y, bottom in axes:
        head(fig, 0.012, bottom + 0.335, letter, title)
        wide = table.pivot(index="draw", columns="method", values=[x, y])
        for k, (m, label) in enumerate(labels):
            if preview and (m not in wide[x] or "chunter" not in wide[x]):
                continue
            dx = wide[x]["chunter"] - wide[x][m]
            dy = wide[y][m] - wide[y]["chunter"]
            valid = dx.notna() & dy.notna()
            dx, dy = dx[valid], dy[valid]
            better = (dx > 1e-12) & (dy > 1e-12)
            worse = (dx < -1e-12) & (dy < -1e-12)
            if not preview:
                row = counts[
                    (counts.panel == "mixed")
                    & (counts["first"] == "chunter")
                    & (counts.second == m)
                    & (counts.gradient == y)
                ]
                if len(row) != 1 or len(dx) != 20:
                    raise ValueError("Incomplete simulation pairs")
                r = row.iloc[0]
                if (len(dx), better.sum(), worse.sum()) != (r.n, r.first_both, r.second_both):
                    raise ValueError("Paired coordinates disagree with the summary")
            if max(abs(dx).max(), abs(dy).max()) > 1.025:
                raise ValueError("Expand the plotting limits")
            ax = fig.add_axes([0.09 + 0.229 * k, bottom, 0.20, 0.262])
            ax.set_xlim(-1.06, 1.06)
            ax.set_ylim(-1.06, 1.06)
            ax.set_xticks([-1, -0.5, 0, 0.5, 1])
            ax.set_yticks([-1, -0.5, 0, 0.5, 1] if k == 0 else [])
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", length=0, pad=2)
            ax.grid(False)
            ax.axhline(0, color="#859098", lw=0.6)
            ax.axvline(0, color="#859098", lw=0.6)
            ax.set_title(label, fontsize=8.3, pad=3, weight="bold")
            if k == 0:
                ax.set_ylabel("Reduction in\ngradient gain", labelpad=4)
            for ids, color, shape in [
                (better, TEAL, "o"),
                (worse, WARM, "s"),
                (~(better | worse), MUTED, "D"),
            ]:
                ax.scatter(
                    dx[ids],
                    dy[ids],
                    color=color,
                    marker=shape,
                    s=16,
                    alpha=0.77,
                    linewidth=0.28,
                    edgecolors="white",
                    zorder=3,
                )
    fig.text(0.53, 0.046, "Cycle agreement of cHunter minus comparator", ha="center", fontsize=8.4)
    finish(fig, folder, "joint", preview)


def fibroblasts(root, folder, preview):
    data = pd.read_csv(root / "markers.csv")
    data = data[(data.scale == "rank") & (data.adjustment == "depth") & data.method.isin(METHODS)]
    labels = [NAMES[m] for m in METHODS]
    fig = plt.figure(figsize=(7.45, 5.5))
    for j, (panel, title) in enumerate([("cap", "Small panel"), ("cap_large", "Large panel")]):
        sub = data[data.panel == panel]
        complete = sub.groupby("task").method.nunique()
        if not preview and (len(complete) != 5 or not (complete == 4).all()):
            raise ValueError("Incomplete sets of marker scores")
        sub = sub[sub.task.isin(complete.index[complete == 4])]
        x = [0.12, 0.624][j]
        head(fig, [0.012, 0.515][j], 0.945, "AB"[j], title + " · prediction")
        head(fig, [0.012, 0.515][j], 0.468, "CD"[j], title + " · RNA peak separation")
        ax = fig.add_axes([x, 0.608, 0.35, 0.268])
        lo = min(-0.05, data.gain_s.min() - 0.03)
        hi = max(0.83, data.gain_s.max() + 0.04)
        categorical(ax, labels, (lo, hi), "Fractional error reduction for spliced RNA")
        for i, m in enumerate(METHODS):
            v = sub[sub.method == m].sort_values("gene")
            interval(ax, v.gain_s, i, COLORS[m], mode="median", width=0.265)
        ax = fig.add_axes([x, 0.122, 0.35, 0.268])
        categorical(ax, labels, (-np.pi - 0.13, np.pi + 0.13), "Spliced minus unspliced peak (radians)")
        ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ["−π", "−π/2", "0", "π/2", "π"])
        for i, m in enumerate(METHODS):
            v = sub[sub.method == m].sort_values("gene").offset.dropna()
            interval(ax, v, i, COLORS[m], mode="median", width=0.265)
        ax.text(0, 1.03, "Spliced earlier", transform=ax.transAxes, va="bottom", color=MUTED, fontsize=7.1)
        ax.text(1, 1.03, "Spliced later", transform=ax.transAxes, ha="right", va="bottom", color=MUTED, fontsize=7.1)
    finish(fig, folder, "fibroblasts", preview)


def prostate(root, folder, preview):
    data = pd.read_csv(root / "prostate.csv")
    data = data[(data.panel == "prostate") & (data.scale == "rank")]
    strength = pd.read_csv(root / "stages.csv")
    strength = strength[(strength.panel == "prostate") & (strength.scale == "rank")]
    with np.load(root / "references.npz") as ref, np.load(root / "estimates.npz") as inputs:
        key = "prostate_49001"
        stages = ref[key + "__stage"]
        raw = {m: inputs[key + "__" + m + "__phase"] for m in METHODS}
    grid = np.linspace(-np.pi, np.pi, 301)
    kappa = 8
    density = {}
    centers = {}
    for m in METHODS:
        theta = rank_phase(raw[m])
        z = np.array([np.exp(1j * theta[stages == s]).mean() for s in range(11)])
        sign = 1 if triplet_signs(np.angle(z)).sum() >= 0 else -1
        phase = sign * (theta - np.angle(z[0]))
        centers[m] = wrap(sign * (np.angle(z) - np.angle(z[0]))) / TAU
        density[m] = np.stack(
            [np.exp(kappa * np.cos(grid[:, None] - phase[stages == s])).mean(1) / (TAU * i0(kappa)) for s in range(11)]
        )
    peak = max(d.max() for d in density.values())
    fig = plt.figure(figsize=(7.45, 7.45))
    head(fig, 0.012, 0.968, "A", "Cell distributions across the intervention")
    guide(fig, 0.55, 0.973, ["Intact", "Castration", "Regeneration"], [MUTED, WARM, TEAL])
    for i, m in enumerate(METHODS):
        ax = fig.add_axes([0.099 + 0.228 * i, 0.556, 0.187, 0.342])
        ax.set_title(NAMES[m], fontsize=9.5, weight="bold", color=COLORS[m], pad=5)
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(10.22, -0.92)
        ax.set_yticks(np.arange(11), STAGES if i == 0 else [""] * 11)
        ax.set_xticks([-0.5, 0, 0.5], ["−0.5", "0", "+0.5"])
        ax.tick_params(axis="x", pad=3)
        ax.axvline(0, lw=0.6, color="#B2C0C6", ls="--", zorder=0)
        for j, d in enumerate(density[m]):
            c = MUTED if j == 0 else WARM if j < 5 else TEAL
            h = 0.88 * d / peak
            ax.axhline(j, color=HAIR, lw=0.5, zorder=0)
            ax.fill_between(grid / TAU, j, j - h, color=c, alpha=0.28, lw=0)
            ax.plot(grid / TAU, j - h, color=c, lw=0.95)
            ax.scatter(centers[m][j], j, s=8, color=c, edgecolor="white", lw=0.3, zorder=4)
    fig.text(0.54, 0.509, "Rank phase (turns from the intact mean)", fontsize=8, ha="center")

    head(fig, 0.012, 0.459, "B", "Chronological triplet agreement")
    ax = fig.add_axes([0.128, 0.272, 0.352, 0.155])
    categorical(
        ax,
        [NAMES[m] for m in METHODS + LINEAR],
        (0.48, 1.015),
        "Fraction in chronological order",
        [0.5, 0.6, 0.7, 0.8, 0.9, 1],
    )
    ax.axhline(3.5, lw=0.6, color=HAIR)
    tests = pd.read_csv(root / "stage_tests.csv")
    tests = tests[(tests.panel == "prostate") & (tests.scale == "rank")].set_index("method")
    for i, m in enumerate(METHODS + LINEAR):
        values = data[data.method == m].triplets
        if m in tests.index:
            ax.scatter(
                tests.loc[m, "null_mean"],
                i,
                facecolor="white",
                edgecolor=INK,
                s=16,
                linewidths=0.8,
                marker="D",
                zorder=5,
            )
        interval(ax, values, i, COLORS[m], width=0.19, mode="range")
    head(fig, 0.518, 0.459, "C", "Return toward intact samples")
    ax = fig.add_axes([0.635, 0.272, 0.34, 0.155])
    categorical(
        ax,
        [NAMES[m] for m in METHODS],
        (-3.24, 3.24),
        "Rank angle to intact, C28 − R28 (rad)",
        [-3, -1.5, 0, 1.5, 3],
    )
    for i, m in enumerate(METHODS):
        interval(ax, data[data.method == m].contrast, i, COLORS[m], width=0.23, mode="range")
    head(fig, 0.012, 0.18, "D", "Within-stage concentration")
    guide(fig, 0.397, 0.185, [NAMES[m] for m in METHODS], [COLORS[m] for m in METHODS])
    ax = fig.add_axes([0.128, 0.065, 0.847, 0.092])
    ax.set_xlim(-0.35, 10.35)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xticks(np.arange(11), STAGES)
    ax.set_yticks([0, 0.5, 1])
    ax.grid(axis="y", color=HAIR, lw=0.55)
    ax.axvline(4.5, color=HAIR, ls="--", lw=0.65)
    ax.set_ylabel("Mean R", fontsize=7.7)
    for i, m in enumerate(METHODS):
        block = strength[strength.method == m]
        for j, x in block.groupby("index"):
            offset = (i - 1.5) * 0.143
            q1, q3 = x.resultant.quantile([0.25, 0.75])
            ax.plot([j + offset] * 2, [q1, q3], color=COLORS[m], lw=1.4)
            ax.scatter(j + offset, x.resultant.mean(), s=11, color=COLORS[m], zorder=4, edgecolor="white", lw=0.25)
    finish(fig, folder, "regeneration", preview)


def composition(root, folder, preview):
    """Compare library-balanced L1 and pooled draws using paired changes."""
    libraries = pd.read_csv(root / "luminal/libraries.csv")
    table = pd.read_csv(root / "luminal/paired.csv")
    selected = libraries.groupby("stage")[["selected_l1", "selected_l2", "selected_l3"]].sum()
    if not (selected.sum(axis=1) == 2000).all() or len(selected) != 11:
        raise ValueError("Missing pooled samples")
    eligible = (
        libraries.drop_duplicates("batch").groupby("stage")[["available_l1", "available_l2", "available_l3"]].sum()
    )
    pool = 100 * (1 - eligible.available_l1 / eligible.sum(axis=1))
    l2 = 100 * selected.selected_l2 / selected.sum(axis=1)
    l3 = 100 * selected.selected_l3 / selected.sum(axis=1)
    fig = plt.figure(figsize=(7.45, 4.55))
    head(fig, 0.012, 0.946, "A", "Luminal composition at each stage")
    guide(fig, 0.51, 0.955, ["Sampled L2", "Sampled L3", "Eligible L2 + L3"], [TEAL, WARM, INK], ["s", "s", "D"])
    ax = fig.add_axes([0.104, 0.596, 0.865, 0.295])
    ax.set_xlim(-0.6, 10.6)
    ax.set_ylim(0, max(25, max(pool.max(), (l2 + l3).max()) * 1.16))
    ax.set_xticks(np.arange(11), STAGES)
    ax.set_ylabel("Share of cells (%)")
    ax.grid(axis="y", color=HAIR, lw=0.55)
    ax.axvline(4.5, color=HAIR, ls="--", lw=0.75)
    ax.bar(l2.index, l2, width=0.54, color=TEAL)
    ax.bar(l3.index, l3, bottom=l2, width=0.54, color=WARM)
    ax.scatter(pool.index, pool, s=16, marker="D", color=INK, edgecolor="white", linewidth=0.55, zorder=4)
    table = table[table.method.isin(METHODS)]
    extent = max(2.5, 1.1 * 100 * table.delta.abs().max())
    for j, (panel, title) in enumerate(
        [("prostate", "Androgen-response panel"), ("prostate_legacy", "Historical 29-gene panel")]
    ):
        head(fig, [0.012, 0.517][j], 0.435, ["B", "C"][j], title)
        ax = fig.add_axes([[0.127, 0.628][j], 0.129, 0.355, 0.255])
        categorical(ax, [NAMES[m] for m in METHODS], (-extent, extent), "Change in agreement (percentage points)")
        for i, m in enumerate(METHODS):
            delta = table.loc[(table.panel == panel) & (table.method == m), "delta"]
            if not preview and len(delta) != 20:
                raise ValueError("Missing paired changes")
            interval(ax, 100 * delta, i, COLORS[m], width=0.22, mode="range")
    finish(fig, folder, "composition", preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Draw watermarked drafts only inside the run directory")
    parser.add_argument(
        "--panels",
        choices=("sim", "cap", "mouse", "composition", "joint"),
        nargs="+",
        default=["sim", "cap", "mouse", "composition", "joint"],
    )
    options = parser.parse_args()
    style()
    root = WORK / "preview" if options.preview else OUT
    path = root / "figures" if options.preview else FIGURES
    for selected in options.panels:
        {"sim": simulations, "cap": fibroblasts, "mouse": prostate, "composition": composition, "joint": joint}[
            selected
        ](root, path, options.preview)
