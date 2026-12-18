"""Build scientific figures from the checked-in results, with no private inputs."""

from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .additional import DIAG
from .biology import OUT as BIO
from .core import REFS, ROOT, SAMPLES
from .screen import OUTPUT, design

FIG = ROOT / "figures"
INK = "#152d42"
SUB = "#476177"
FAINT = "#d7e1e9"
TEAL = "#00796d"
NAVY = "#20589a"
PINK = "#bd3458"
AMBER = "#b65116"
PURPLE = "#7050a5"
COLORS = [PURPLE, AMBER, TEAL, NAVY]
GROUPS = ["Intact", "Castration", "Regeneration 1–3 d", "Regeneration 7–28 d"]
EARLY_COLORS = [AMBER, "#965b9a", NAVY, "#009373", "#638031"]
EARLY_GROUPS = ["Castration 28 d", "Regen. 1 d", "Regen. 2 d", "Regen. 3 d", "Regen. 7 d"]
CONFIG = {
    "primary": "3 PCs, no trimming",
    "pc2": "2 PCs",
    "pc5": "5 PCs",
    "post02": "3 PCs, trim 2% after smoothing",
    "unsmoothed": "3 PCs, no smoothing",
    "cross": "HVGs from the other window",
    "detected": "Detected in ≥1% of cells",
    "renorm": "Renormalize, keep genes",
    "second": "Second log, keep genes",
    "second_hvg": "Second log, reselect HVGs",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": SUB,
        "axes.edgecolor": FAINT,
        "axes.linewidth": 0.9,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=165, facecolor="white")
    plt.close(fig)


def line(fig, y, x0=0.04, x1=0.96):
    fig.add_artist(Line2D([x0, x1], [y, y], lw=0.9, color=FAINT, transform=fig.transFigure))


def header(fig, title, subtitle):
    fig.text(0.041, 0.959, title, ha="left", va="top", fontsize=20, weight="bold")
    fig.text(0.042, 0.906, subtitle, fontsize=11.5, color=SUB, va="top")


def legend(fig, colors, names, x, y, gap=None):
    for i, (color, label) in enumerate(zip(colors, names, strict=True)):
        fig.add_artist(Line2D([x], [y], marker="o", color=color, markersize=6.8, transform=fig.transFigure))
        fig.text(x + 0.012, y, label, fontsize=10.3, va="center", color=SUB)
        x += gap[i] if gap else 0.15


@lru_cache(maxsize=1)
def results():
    df = pd.read_csv(OUTPUT / "scores.csv.gz")
    r = pd.read_csv(OUTPUT / "rankings.csv")
    return pd.concat([df, pd.read_csv(DIAG / "before-draws.csv")]), pd.concat([r, pd.read_csv(DIAG / "before.csv")])


def sensitivity():
    df, rankings = results()
    fig = plt.figure(figsize=(14, 8.1))
    header(
        fig,
        "How preprocessing changes the pathway ranks",
        "Each dot is one balanced sample of 1,100 cells. Diamonds rank the median ring score across ten samples. Rank 1 is strongest.",
    )
    labels = ["Rank", "Top 5", "Genes"]
    lefts = [0.258, 0.629]
    for i, (w, k, c) in enumerate([("all", REFS[0], NAVY), ("early", REFS[2], TEAL)]):
        x0 = lefts[i]
        fig.text(x0, 0.823, k + "  ·  " + ["all stages", "early regeneration"][i], weight="bold", color=c, fontsize=13)
        ax = fig.add_axes([x0, 0.189, 0.198, 0.559])
        ax.set(xlim=(-1, 52), ylim=(9.5, -0.5), xticks=[1, 10, 20, 30, 40, 50], yticks=[])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=3, labeltop=True, labelbottom=False, labelsize=9)
        ax.axvspan(0.5, 5.5, color=c, alpha=0.06, zorder=-2)
        ax.grid(axis="x", color=FAINT, lw=0.6, zorder=-1)
        r = rankings[(rankings.window == w) & (rankings.pathway == k)].set_index("recipe")
        trials = df[(df.window == w) & (df.pathway == k)]
        for j, label in enumerate(labels):
            fig.text(x0 + 0.224 + 0.048 * j, 0.754, label, color=SUB, ha="center", fontsize=9.5)
        for row, (key, text) in enumerate(CONFIG.items()):
            mid = 0.189 + 0.559 * (9.5 - row) / 10
            if not i:
                fig.text(0.042, mid, text, weight="bold" if row == 0 else "normal", va="center", fontsize=10.4)
                if row in (0, 4, 6):
                    line(fig, mid - 0.027)
            v = r.loc[key]
            pts = trials[trials.recipe == key].sample_rank.to_numpy()
            offsets = np.linspace(-0.19, 0.19, len(pts))
            ax.scatter(pts, row + offsets, s=23, color="#8a9dae", linewidth=0, zorder=2)
            ax.scatter([v["rank"]], [row], marker="D", s=56, color=c, edgecolors="white", lw=0.8, zorder=5)
            for j, val in enumerate([str(int(v["rank"])), f"{int(v.top_five)}/10", int(v.genes)]):
                fig.text(
                    x0 + 0.224 + 0.048 * j,
                    mid,
                    str(val),
                    va="center",
                    ha="center",
                    fontsize=10.5,
                    color=c if not j else INK,
                    weight="bold" if not j else "normal",
                )
    line(fig, 0.181)
    fig.text(0.042, 0.136, "All 6,065 early cells", fontsize=11, weight="bold")
    fig.text(
        0.258,
        0.136,
        "E2F Targets ranked first in both single fits, using either one log or two with reselected genes.",
        fontsize=10.8,
    )
    fig.text(
        0.042,
        0.082,
        "Top 5 counts samples ranked 1–5. HVGs are highly variable genes selected within a time window. Each alternative changes the first row as labelled.",
        fontsize=9.9,
        color=SUB,
    )
    fig.text(
        0.042,
        0.052,
        "The second log follows renormalization. Both steps operate across the transcriptome. All fits shown here exclude global MAGIC.",
        fontsize=9.9,
        color=SUB,
    )
    save(fig, "ranks.png")


def view(x, angle=-13, tilt=18):
    if x.shape[1] == 2:
        return np.c_[x, np.zeros(len(x))]
    a, b = np.deg2rad([angle, tilt])
    u = x[:, 0] * np.cos(a) + x[:, 1] * np.sin(a)
    v = -x[:, 0] * np.sin(a) + x[:, 1] * np.cos(a)
    return np.c_[u, v * np.cos(b) + x[:, 2] * np.sin(b), -v * np.sin(b) + x[:, 2] * np.cos(b)]


def bounds(points):
    y = np.vstack(points)[:, :2]
    return (y.min(0) + y.max(0)) / 2, np.ptp(y, axis=0) * 0.54


def cloud(ax, v, color, limits, *, trace=None, removed=None, axes=True, size=10):
    center, delta = limits
    aspect = ax.get_position().width * ax.figure.get_figwidth() / (ax.get_position().height * ax.figure.get_figheight())
    r = max(delta[1], delta[0] / aspect)
    ax.set_xlim(center[0] - r * aspect, center[0] + r * aspect)
    ax.set_ylim(center[1] - r, center[1] + r)
    ax.set_aspect("equal")
    z = np.argsort(v[:, 2])
    ax.scatter(*v[z, :2].T, c=color[z], s=size, lw=0, alpha=0.61)
    if trace is not None:
        loop = v[np.r_[trace, trace[0]], :2]
        ax.plot(*loop.T, lw=2.8, color="white", alpha=0.9)
        ax.plot(*loop.T, lw=1.3, color=INK, alpha=0.95)
    if removed is not None:
        ax.scatter(*v[removed, :2].T, marker="x", s=19, c=PINK, lw=1.1)
    ax.axis("off")
    if axes:
        # Same orthographic camera as the points.
        for i, (u, y, _) in enumerate(view(np.eye(3))):
            x0, y0 = 0.075, 0.102
            x1, y1 = x0 + u * 0.064, y0 + y * 0.080
            ax.plot([x0, x1], [y0, y1], lw=0.8, c=SUB, transform=ax.transAxes, clip_on=False)
            ax.text(
                x1 + [0.019, 0.001, -0.025][i],
                y1 + [-0.002, 0.024, 0.005][i],
                str(i + 1),
                ha="center",
                va="center",
                fontsize=7,
                color=SUB,
                transform=ax.transAxes,
            )


def diagram(ax, h, lim, score):
    ax.plot([0, lim], [0, lim], ls="--", color="#9db0bc", lw=0.9)
    ax.scatter(*h.T, s=8, c=NAVY, lw=0, alpha=0.43)
    if len(h):
        b, d = h[(h[:, 1] - h[:, 0]).argmax()]
        ax.plot([b, b], [b, d], color=PINK, lw=1.3)
        ax.scatter(b, d, s=35, c=PINK, marker="D", zorder=4, edgecolors="white", lw=0.6)
    ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal")
    ax.tick_params(labelsize=8, pad=1, length=2)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.set_xlabel("Birth", labelpad=1, fontsize=9)
    ax.set_ylabel("Death", labelpad=1, fontsize=9)
    ax.text(
        0.5, 1.018, f"Ring {score:.3f}", transform=ax.transAxes, fontsize=9.5, weight="bold", va="bottom", ha="center"
    )


def labels_for(w, stage):
    if w == "all":
        return np.array(COLORS)[np.select([stage == 0, stage < 5, stage <= 7], [0, 1, 2], default=3)]
    return np.array(EARLY_COLORS)[stage - 4]


def retrieve(w, recipe, name):
    t, r = results()
    p = list(design()["terms"]).index(name)
    s = SAMPLES[0]
    key = f"{recipe}_{s}_{p:02}"
    group = "main" if recipe in ("primary", "pc2", "pc5", "post02") else "other"
    with np.load(OUTPUT / f"{group}-{w}-geometry.npz") as f, np.load(OUTPUT / f"{group}-{w}-diagrams.npz") as g:
        pc, x, h = f[key + "_pc"], f[key + "_x"], g[key + "_h"]
        ids = g[key + "_ids"] if key + "_ids" in g else np.arange(len(x))
        if recipe == "primary":
            before = g[key + "_raw_h"]
            raw = t[(t.window == w) & (t.recipe == "unsmoothed") & (t.panel == p) & (t.seed == s)].iloc[0]
        else:
            with np.load(DIAG / "first-draw-raw.npz") as b:
                before = b[w + "_" + key + "_raw_h"]
            rawt = pd.read_csv(DIAG / "first-draw-raw.csv")
            raw = rawt[(rawt.window == w) & (rawt.recipe == recipe) & (rawt.panel == p)].iloc[0]
    z = t[(t.window == w) & (t.seed == s) & (t.panel == p) & (t.recipe == recipe)].iloc[0]
    summary = r[(r.window == w) & (r.panel == p) & (r.recipe == recipe)].iloc[0]
    stages = design()["stage"][design()[w][0]]
    trace = None
    for q in [group, "paired-markers"]:
        with np.load(BIO / (q + ".npz")) as f:
            if key + "_trace" in f:
                trace = f[key + "_trace"]
                break
    return {
        "pc": pc,
        "x": x,
        "ids": ids,
        "before": before,
        "after": h,
        "raw_score": raw.ring,
        "score": z.ring,
        "genes": int(z.genes),
        "rank": int(summary["rank"]),
        "top": int(summary.top_five),
        "trace": trace,
        "color": labels_for(w, stages),
        "stages": stages,
    }


def comparison(window):
    is_all = window == "all"
    name = REFS[0] if is_all else REFS[2]
    fig = plt.figure(figsize=(14.6, 11.0))
    header(
        fig,
        name + (" across all stages" if is_all else " in early regeneration"),
        "First balanced draw  ·  1,100 cells  ·  same camera and scale within each pair  ·  no global MAGIC",
    )
    if is_all:
        legend(fig, COLORS, GROUPS, 0.047, 0.854, [0.081, 0.108, 0.154, 0.17])
    else:
        legend(fig, EARLY_COLORS, EARLY_GROUPS, 0.047, 0.854, [0.127, 0.098, 0.098, 0.098, 0.098])
    fig.add_artist(Line2D([0.607, 0.632], [0.854, 0.854], lw=1.4, c=INK, transform=fig.transFigure))
    fig.text(0.64, 0.854, "Representative loop", fontsize=10.3, va="center", color=SUB)
    fig.add_artist(Line2D([0.797], [0.854], marker="D", color=PINK, markersize=6, transform=fig.transFigure))
    fig.text(0.81, 0.854, "Longest interval", fontsize=10.3, va="center", color=SUB)
    line(fig, 0.83)
    for x, label in [
        (0.281, "Before smoothing"),
        (0.521, "After smoothing"),
        (0.716, "H₁ before"),
        (0.887, "H₁ after"),
    ]:
        fig.text(x, 0.798, label, ha="center", weight="bold", fontsize=11)
    specs = [
        ("primary", "Single log", "Primary HVGs"),
        ("detected", "Single log", "Detected in ≥1%") if is_all else ("second", "Two steps", "Primary HVGs"),
        ("second_hvg", "Two steps", "Reselected HVGs"),
    ]
    for j, (recipe, title, filter_name) in enumerate(specs):
        data = retrieve(window, recipe, name)
        v, w = view(data["pc"]), view(data["x"])
        lim = bounds([v, w])
        bottom = 0.582 - 0.246 * j
        line(fig, bottom - 0.047)
        c = TEAL if not is_all else NAVY
        fig.text(0.041, bottom + 0.147, title, weight="bold", color=c, fontsize=11.6)
        fig.text(0.041, bottom + 0.118, filter_name, color=SUB, fontsize=10.1)
        fig.text(0.041, bottom + 0.090, f"{data['genes']} genes", fontsize=10.1, color=SUB)
        fig.text(0.041, bottom + 0.039, f"Rank {data['rank']} / 50", weight="bold", fontsize=11.7)
        fig.text(0.041, bottom + 0.011, f"Top five in {data['top']}/10", fontsize=9.7, color=SUB)
        cloud(fig.add_axes([0.163, bottom - 0.011, 0.235, 0.21]), v, data["color"], lim)
        cloud(
            fig.add_axes([0.405, bottom - 0.011, 0.235, 0.21]), w, data["color"][data["ids"]], lim, trace=data["trace"]
        )
        cap = max([data[k].max(initial=0) for k in ("before", "after")]) * 1.15
        for x0, k, score in [(0.656, "before", "raw_score"), (0.827, "after", "score")]:
            diagram(fig.add_axes([x0, bottom + 0.018, 0.12, 0.161]), data[k], cap, data[score])
    fig.text(
        0.042,
        0.017,
        "Ranks use the median after smoothing across ten draws. Diagrams show loop birth and death distances for draw 1. The longest interval is highlighted.",
        color=SUB,
        fontsize=9.9,
    )
    save(fig, "androgen.png" if is_all else "e2f.png")


def pilot_example(name, d, trim):
    data = ROOT / "pilot"
    bio = name in {"androgen93", "early48", "early71"}
    seed, which = (49001, "transfer") if bio else (24101, "check")
    k = f"{name}_{seed}_d{d}_"
    t = pd.read_csv(data / (which + ".csv"))
    r = t[(t.case == name) & (t.pcs == d) & (t.trim == trim)]
    with np.load(data / "examples.npz") as a, np.load(data / (which + "-fits.npz")) as b:
        x = a[k + "none_x"]
        removed = b[k + trim + "_drop"]
        c = np.full(len(x), NAVY)
        if bio:
            w = "all" if name == "androgen93" else "early"
            c = labels_for(w, design()["stage"][design()[w][0]])
        elif name in ("cycle", "mixed"):
            c = plt.get_cmap("twilight_shifted")((b[f"{name}_{seed}_truth"] / (2 * np.pi)) % 1)
    return view(x), c, removed, float(r[r.seed == seed].ring.iloc[0]), float(r.ring.median())


def trimming():
    fig = plt.figure(figsize=(13, 9.3))
    header(
        fig,
        "What a density filter removes",
        "After six local PCA passes, cells with the most distant 15th neighbour are removed once. Red crosses mark those cells.",
    )
    line(fig, 0.862)
    for x, label in [(0.316, "No trimming"), (0.582, "Trim 2%"), (0.848, "Trim 5%")]:
        fig.text(x, 0.826, label, weight="bold", ha="center", fontsize=12)
    for j, (name, title, note) in enumerate(
        [
            ("inside", "Ring with noise", "18 interior points"),
            ("disk", "Filled disk", "No true hole"),
            ("androgen93", "Androgen Response", "All stages, 93 genes"),
        ]
    ):
        bottom = 0.601 - 0.248 * j
        fig.text(0.041, bottom + 0.129, title, fontsize=11.7, weight="bold")
        fig.text(0.041, bottom + 0.098, note, color=SUB, fontsize=10.4)
        fig.text(0.041, bottom + 0.052, "1,100 cells" if j == 2 else "600 points", color=SUB, fontsize=10.3)
        line(fig, bottom - 0.048)
        for i, trim in enumerate(("none", "post02", "post05")):
            v, c, removed, example, median = pilot_example(name, 3, trim)
            mid = 0.316 + 0.266 * i
            if j == 2:
                c = np.full(len(c), TEAL)
            ax = fig.add_axes([mid - 0.119, bottom + 0.001, 0.238, 0.204])
            mask = np.ones(len(c), bool)
            mask[removed] = False
            cloud(ax, v[mask], c[mask], bounds([v]), size=8.5, axes=False)
            if len(removed):
                ax.scatter(*v[~mask, :2].T, s=23, c=PINK, marker="x", lw=1.1)
            fig.text(mid, bottom - 0.026, f"Ring {example:.3f}   ·   Median {median:.3f}", ha="center", fontsize=10.2)
    fig.text(
        0.041,
        0.026,
        "Three PCs. Each row shows its first draw. Medians use eight held-out simulations or three balanced prostate samples.",
        color=SUB,
        fontsize=10.2,
    )
    save(fig, "trimming.png")


def dimensions():
    fig = plt.figure(figsize=(12.7, 10.6))
    header(
        fig,
        "The effect of keeping more principal components",
        "First held-out or balanced draw. All scores use the full fitted space. Five-PC views project onto the first three axes.",
    )
    line(fig, 0.865)
    for x, label in [(0.323, "2 PCs"), (0.58, "3 PCs"), (0.837, "5 PCs")]:
        fig.text(x, 0.83, label, weight="bold", ha="center", fontsize=12)
    for j, (name, title, note) in enumerate(
        [
            ("cycle", "Isolated cycle", "150 genes"),
            ("mixed", "Cycle + gradient", "150 + 150 genes"),
            ("androgen93", "Androgen Response", "All stages, 93 genes"),
            ("E2F Targets", "E2F Targets", "Early, 58 genes"),
        ]
    ):
        bottom = 0.662 - 0.194 * j
        fig.text(0.041, bottom + 0.091, title, weight="bold", fontsize=11.5)
        fig.text(0.041, bottom + 0.063, note, color=SUB, fontsize=10.5)
        fig.text(0.041, bottom + 0.029, "600 cells" if j < 2 else "1,100 cells", color=SUB, fontsize=10.2)
        line(fig, bottom - 0.033)
        samples = []
        for d, method in [(2, "pc2"), (3, "primary"), (5, "pc5")]:
            if j == 3:
                a = retrieve("early", method, name)
                v, c, example = view(a["x"]), np.full(len(a["x"]), TEAL), a["score"]
            else:
                v, c, _, example, _ = pilot_example(name, d, "none")
                if j == 2:
                    c = np.full(len(c), NAVY)
            samples.append((v, c, example))
        lim = bounds([v for v, _, _ in samples])
        for i, (v, c, example) in enumerate(samples):
            mid = 0.323 + 0.257 * i
            ax = fig.add_axes([mid - 0.117, bottom + 0.002, 0.234, 0.143])
            cloud(ax, v, c, lim, size=8.5, axes=False)
            fig.text(mid, bottom - 0.018, f"Ring {example:.3f}", ha="center", fontsize=10.1)
    fig.text(
        0.041,
        0.018,
        "Synthetic colours follow the simulated phase. Prostate colours identify the panel. All fits use six local PCA passes and no trimming.",
        color=SUB,
        fontsize=10.2,
    )
    save(fig, "dimensions.png")


def marker_figure():
    m = pd.read_csv(BIO / "paired-markers.csv").query("pathway=='E2F Targets'")
    d = design()
    t = BIO / "paired-markers.npz"
    fig = plt.figure(figsize=(13.4, 8.1))
    header(
        fig,
        "Cell-cycle markers along the early E2F coordinate",
        "18 S-phase and 27 G2/M markers lie outside all early Hallmark panels under both variable-gene rules.",
    )
    legend(fig, [NAVY, AMBER], ["S phase", "G2/M"], 0.046, 0.848, [0.092, 0.09])
    fig.text(
        0.237,
        0.848,
        "Small points show individual cells in draw 1. Curves show the fit after accounting for library.",
        va="center",
        color=SUB,
        fontsize=10.3,
    )
    line(fig, 0.816)
    for j, (r, title) in enumerate([("primary", "Single log, 58 genes"), ("second_hvg", "Two steps, 55 genes")]):
        yy = 0.528 - 0.336 * j
        fig.text(0.066, yy + 0.228, title, weight="bold", fontsize=12.5)
        key = f"{r}_{SAMPLES[0]}_{list(d['terms']).index(REFS[2]):02}_"
        with np.load(t) as a:
            ok = a[key + "support"]
            phi = 2 * np.pi * a[key + "phase"][ok]
            ids = a[key + "rows"][ok]
            values = a[key + "signals"][ok]
        lib = 2 * d["stage"][ids] + d["library"][ids]
        covar = np.c_[np.cos(phi), np.sin(phi)]
        strata = (lib[:, None] == np.unique(lib)[None, :]).astype(float)
        z = np.c_[covar, strata]
        beta = np.linalg.lstsq(z, values, rcond=None)[0]
        adjusted = values - strata @ beta[2:]
        grid = np.linspace(0, 360, 361)
        prediction = np.c_[np.cos(np.radians(grid)), np.sin(np.radians(grid))] @ beta[:2]
        ax = fig.add_axes([0.074, yy, 0.477, 0.194])
        for col, color in enumerate([NAVY, AMBER]):
            ax.scatter(np.degrees(phi), adjusted[:, col], s=4, c=color, lw=0, alpha=0.18)
            ax.plot(grid, prediction[:, col], color=color, lw=2.2)
            peak = grid[prediction[:, col].argmax()]
            ax.scatter([peak], [prediction[:, col].max()], s=42, c=color, edgecolor="white", lw=0.8, zorder=5)
        ax.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], ylabel="Adjusted expression")
        ax.set_xlabel("Circular coordinate (degrees)", fontsize=9.5, labelpad=2)
        ax.tick_params(labelsize=9, length=2)
        ax.grid(axis="y", lw=0.7, c=FAINT, zorder=0)
        block = m[m.recipe == r]
        fig.text(0.603, yy + 0.227, "Ten balanced draws", weight="bold", fontsize=11.5)
        for z0, (label, key, color, scale) in enumerate(
            [
                ("S phase  R²", "s_r2", NAVY, 1),
                ("G2/M  R²", "g2m_r2", AMBER, 1),
                ("Peak separation", "gap_deg", INK, 90),
            ]
        ):
            base = yy + 0.15 - z0 * 0.067
            fig.text(0.603, base, label, fontsize=10.3, va="center")
            side = fig.add_axes([0.74, base - 0.015, 0.146, 0.032])
            values = block[key].to_numpy()
            mid = np.median(values)
            side.set(xlim=(-0.045 * scale, 1.045 * scale), ylim=(-1, 1))
            side.plot([0, scale], [0, 0], color=FAINT, zorder=0)
            side.scatter(values, np.linspace(-0.44, 0.44, len(values)), color=color, s=23, lw=0, alpha=0.55)
            side.scatter([mid], [0], marker="D", color=color, edgecolor="white", s=56, lw=0.8)
            side.axis("off")
            fig.text(
                0.907,
                base,
                f"{mid:.2f}" if scale == 1 else f"{mid:.0f}°",
                weight="bold",
                color=color,
                fontsize=11,
                va="center",
            )
    line(fig, 0.111)
    fig.text(
        0.042,
        0.077,
        "R² is the fraction of within-library marker variation explained by one sine and cosine. Peak separation is the shorter angle between the fitted peaks.",
        fontsize=9.7,
        color=SUB,
    )
    fig.text(
        0.042,
        0.043,
        "Each panel has its own phase origin and orientation. Points on the right are individual draws. Diamonds and numbers show medians. R² spans 0–1 and the angle axis spans 0–90°.",
        fontsize=9.3,
        color=SUB,
    )
    save(fig, "markers.png")


def size_figure():
    m = pd.read_csv(OUTPUT / "primary.csv")
    fig = plt.figure(figsize=(13, 6.2))
    header(
        fig,
        "How pathway size relates to the ring score",
        "Each point is one Hallmark gene set. The vertical axis shows the median over ten samples. Coloured points mark the four focal pathways.",
    )
    line(fig, 0.83)
    cols = [NAVY, AMBER, TEAL, PURPLE]
    for j, window in enumerate(("all", "early")):
        z = m[m.window == window].set_index("pathway")
        left = 0.086 + 0.479 * j
        ax = fig.add_axes([left, 0.238, 0.38, 0.47])
        ax.scatter(z.genes, z.score, s=31, color="#92a6b8", lw=0, alpha=0.8)
        for k, c in zip(REFS, cols, strict=True):
            ax.scatter([z.at[k, "genes"]], [z.at[k, "score"]], s=68, c=c, edgecolor="white", lw=0.8, zorder=3)
        rho = z.genes.corr(z.score, method="spearman")
        fig.text(
            left,
            0.75,
            ("All stages" if j == 0 else "Early regeneration") + f"    ·    Spearman correlation  {rho:.2f}",
            weight="bold",
            fontsize=12,
        )
        ax.set(xlim=(0, 105), ylim=(0, 0.12), xlabel="Retained genes", ylabel="Median ring score")
        ax.tick_params(length=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.65, color=FAINT)
    legend(fig, cols, REFS, 0.19, 0.105, [0.19, 0.173, 0.148, 0.14])
    fig.text(
        0.042,
        0.038,
        "Spearman correlation measures whether gene count and score tend to rank pathways similarly. A value of 1 indicates identical ordering.",
        color=SUB,
        fontsize=9.7,
    )
    save(fig, "size.png")


if __name__ == "__main__":
    sensitivity()
    comparison("all")
    comparison("early")
    dimensions()
    trimming()
    marker_figure()
    size_figure()
