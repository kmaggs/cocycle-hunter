"""Show the same fitted cycle across early regeneration days and their two libraries."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cycle_plot import INK, PAL, SUB
from .regen_coordinate import OUT, SOURCE

LABELS = {4: "Castration day 28", 5: "Regen day 1", 6: "Regen day 2", 7: "Regen day 3", 8: "Regen day 7"}
BAND = (0.05, 0.15)  # Chosen visually to describe the dense baseline cluster.
LINE = "#e1e9ed"
SHADE = "#e0f1ed"
GREEN = "#126855"
BLUE = "#006ba2"
ORANGE = "#ce4816"


def data():
    with np.load(SOURCE / "geometry.npz") as g, np.load(OUT / "Small.npz") as p:
        x = p["phase"]
        np.testing.assert_array_equal(g["full_rows"], np.arange(len(x)))
        if not (p["supported"].all() and np.all((0 <= x) & (x < 1))):
            raise ValueError("Expected a valid coordinate for every cell")
        df = pd.DataFrame(
            {
                "row": g["full_rows"],
                "stage": g["stage"],
                "library": g["library"],
                "coordinate": x,
                "s_mean": g["s"],
                "g2m_mean": g["g2m"],
            }
        )
    df.insert(2, "day_label", df.stage.map(LABELS))
    df["in_band"] = df.coordinate.between(*BAND, inclusive="left")
    df["bin"] = np.floor(20 * df.coordinate).astype(int)
    rows = []
    for stage, part in df.groupby("stage"):
        for lib, subset in [("pooled", part), *part.groupby("library")]:
            n = len(subset)
            count = int(subset.in_band.sum())
            rows.append([stage, LABELS[stage], lib, n, count, count / n * 100])
    days = pd.DataFrame(rows, columns=["stage", "day_label", "library", "cells", "in_band", "percent_in_band"])
    profile = df.groupby("bin").agg(cells=("row", "size"), s_mean=("s_mean", "mean"), g2m_mean=("g2m_mean", "mean"))
    profile.insert(0, "center", (profile.index + 0.5) / 20)
    return df, days, profile


def base(ax):
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 11))
    ax.tick_params(length=0, labelsize=11, colors=SUB, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.axvspan(*BAND, color=SHADE, lw=0, zorder=-2)
    ax.grid(axis="x", color=LINE, lw=0.75)


def scatter(df, days, profile):
    fig = plt.figure(figsize=(12, 8.6), facecolor="white")
    fig.text(0.042, 0.942, "Cell-cycle coordinate across prostate regeneration", fontsize=21, weight="bold", color=INK)
    fig.text(
        0.043,
        0.898,
        "6,065 luminal cells   ·   48 genes   ·   Local PCA smoothing followed by cHunter",
        fontsize=12,
        color=SUB,
    )
    fig.text(0.043, 0.842, "Cell colour", fontsize=11, color=INK, weight="bold")
    fig.text(0.191, 0.842, "Higher G2/M", fontsize=11, color=ORANGE, ha="left")
    key = fig.add_axes([0.303, 0.841, 0.155, 0.013])
    key.imshow(np.linspace(-1, 1, 256)[None, :], aspect="auto", cmap=PAL)
    key.axis("off")
    fig.text(0.471, 0.842, "Higher S", fontsize=11, color=BLUE)
    fig.text(0.933, 0.83, "Share in band\n0.05–0.15", ha="center", fontsize=11, color=GREEN, weight="bold")
    left, width = 0.19, 0.67
    ax = fig.add_axes([left, 0.367, width, 0.438])
    base(ax)
    ax.set(ylim=(-0.50, 4.50), yticks=[])
    ax.tick_params(labelbottom=False)
    for y in np.arange(0.5, 4, 1):
        ax.axhline(y, color="#bbced6" if y == 3.5 else LINE, lw=1, zorder=-1)
    rng = np.random.default_rng(4871)
    for stage, group in df.groupby("stage"):
        y = 8 - stage
        g = group.iloc[rng.permutation(len(group))]
        ax.scatter(
            g.coordinate,
            y + rng.uniform(-0.326, 0.326, len(g)),
            c=g.s_mean - g.g2m_mean,
            cmap=PAL,
            vmin=-0.25,
            vmax=0.25,
            s=12,
            alpha=0.77,
            lw=0,
            clip_on=True,
        )
        lab = ax.get_yaxis_transform()
        ax.text(
            -0.028,
            y + 0.108,
            LABELS[stage],
            transform=lab,
            ha="right",
            va="center",
            fontsize=12,
            weight="bold",
            color=INK,
        )
        ax.text(-0.028, y - 0.164, f"{len(g):,} cells", transform=lab, ha="right", va="center", fontsize=10, color=SUB)
        summary = days[(days.stage == stage) & (days.library == "pooled")].iloc[0]
        ax.text(
            1.108,
            y,
            f"{summary.percent_in_band:.1f}%",
            ha="center",
            va="center",
            transform=lab,
            fontsize=15,
            color=GREEN,
            weight="bold",
        )
    fig.text(left, 0.326, "Held-out marker expression across all five stages", color=INK, weight="bold", fontsize=12)
    ax = fig.add_axes([left, 0.141, width, 0.163])
    base(ax)
    ax.set(ylim=(0, 0.65), yticks=[0, 0.2, 0.4, 0.6])
    ax.set_ylabel("Mean log expression", fontsize=11, color=SUB, labelpad=12)
    ax.set_xlabel(
        "cHunter cell-cycle coordinate     ·     0 and 1 are the same position", fontsize=12, color=INK, labelpad=9
    )
    ax.grid(axis="y", color=LINE, lw=0.75)
    for col, label, color in [("s_mean", "S", BLUE), ("g2m_mean", "G2/M", ORANGE)]:
        a = profile[col].to_numpy()
        centers = profile.center.to_numpy()
        ax.plot(
            np.r_[centers[-1] - 1, centers, centers[0] + 1],
            np.r_[a[-1], a, a[0]],
            "o-",
            ms=4,
            lw=2.3,
            color=color,
            label=label,
        )
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1, 0.51),
        frameon=False,
        fontsize=11,
        labelcolor="linecolor",
        handlelength=1.4,
    )
    fig.text(
        0.043,
        0.031,
        "Each dot is one cell. Vertical jitter separates dots. The shaded band marks the dense baseline cluster.",
        fontsize=10.5,
        color=SUB,
    )
    fig.savefig(OUT / "day.png", dpi=180)
    plt.close(fig)


def libraries(df, days):
    """Scale each library to 100% so large libraries do not dominate the comparison."""
    fig, axes = plt.subplots(5, 1, figsize=(12, 8.5), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.824, bottom=0.117, left=0.205, right=0.822, hspace=0.21)
    fig.text(
        0.04, 0.943, "Cell-cycle distributions in the two libraries per stage", color=INK, weight="bold", fontsize=20
    )
    fig.text(
        0.041,
        0.904,
        "Each bar shows the percentage of cells in a 0.05-wide interval within one library.",
        color=SUB,
        fontsize=12,
    )
    colors = ["#196c86", "#b96a25"]
    fig.text(0.902, 0.868, "Share in 0.05–0.15", color=GREEN, fontsize=11, ha="center", weight="bold")
    for lib, color in enumerate(colors, 1):
        fig.text(0.86 + (lib - 1) * 0.084, 0.84, f"Library {lib}", ha="center", color=color, weight="bold", fontsize=10)
    for ax, (stage, group) in zip(axes, df.groupby("stage"), strict=True):
        base(ax)
        ax.set(ylim=(0, 100), yticks=[0, 50, 100], yticklabels=["0", "50", "100%"])
        ax.tick_params(labelsize=9.5)
        ax.grid(axis="y", color=LINE, lw=0.7)
        ax.axhline(0, color=SUB, lw=0.7)
        ax.text(
            -0.089,
            0.49,
            LABELS[stage],
            ha="right",
            va="center",
            transform=ax.transAxes,
            color=INK,
            fontsize=11.5,
            weight="bold",
        )
        for lib, color in enumerate(colors, 1):
            idx = group.library == lib
            count = np.bincount(group.loc[idx, "bin"], minlength=20)
            ax.bar(
                (np.arange(20) + 0.5) / 20 + (lib - 1.5) * 0.021,
                100 * count / idx.sum(),
                width=0.020,
                color=color,
                label=f"Library {lib}",
            )
            row = days[(days.stage == stage) & (days.library == lib)].iloc[0]
            xp = (0.86 + (lib - 1) * 0.084 - 0.205) / (0.822 - 0.205)
            ax.text(
                xp,
                0.60,
                f"{row.percent_in_band:.1f}%",
                color=color,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=12,
                weight="bold",
            )
            ax.text(
                xp,
                0.30,
                f"n = {row.cells:,}",
                color=SUB,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9.5,
            )
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncol=2, fontsize=11, borderaxespad=0)
    axes[-1].set_xlabel(
        "cHunter cell-cycle coordinate     ·     0 and 1 are the same position", color=INK, fontsize=12, labelpad=10
    )
    fig.text(
        0.042,
        0.022,
        "The 48-gene fit uses all 6,065 early-window cells together. Library numbers identify samples within each stage.",
        fontsize=10.5,
        color=SUB,
    )
    fig.savefig(OUT / "libraries.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    df, days, profile = data()
    df.to_csv(OUT / "cells.csv", index=False)
    days.to_csv(OUT / "by_day.csv", index=False)
    profile.to_csv(OUT / "marker_profile.csv")
    scatter(df, days, profile)
    libraries(df, days)
