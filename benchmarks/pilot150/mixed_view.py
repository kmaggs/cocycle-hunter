"""Comparison of two polar angles and two cHunter estimates on the same mixed observations."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..embedding import alignment
from ..embedding_views import INK, MUTED
from ..phase_metrics import TAU
from .data import gradient, truth
from .gallery import FOLDER, cloud, legend, read
from .jobs import DIFFUSION, PRIMARY


def mixed_plate(seed, tag):
    columns = [
        ("polar_base", "Original PCA", "PC1–2 angle"),
        ("polar_gene_robustnb", "Adjusted PCA", "PC1–2 angle"),
        (PRIMARY, "Adjusted + local PCA", "cHunter on 3 coordinates"),
        (DIFFUSION, "Adjusted + diffusion", "cHunter on 24 coordinates"),
    ]
    t = truth(seed)
    grad, _ = gradient(seed)
    fig = plt.figure(figsize=(13.7, 10.45), facecolor="white")
    fig.text(0.026, 0.96, f"Cycle with an independent gradient   /   {seed}", color=INK, weight="bold", fontsize=16)
    fig.text(0.026, 0.931, "150 cyclic and 150 gradient genes    ·    3,000 cells", color=MUTED, fontsize=10.7)
    legend(fig)
    g = fig.add_axes([0.535, 0.95, 0.134, 0.009])
    g.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap="viridis", extent=(0, 1, 0, 1))
    g.set_xticks([0, 1], ["Low", "High"])
    g.tick_params(axis="x", colors=MUTED, labelsize=8, length=0)
    g.set_yticks([])
    g.spines[:].set_visible(False)
    fig.text(0.535, 0.966, "Gradient", fontsize=9.5, color=MUTED)
    for y in [0.905, 0.196, 0.099]:
        fig.add_artist(Line2D([0.026, 0.974], [y, y], transform=fig.transFigure, lw=0.85, c="#dbe3e7"))
    for y, label in [(0.736, "True phase"), (0.523, "True gradient"), (0.309, "Fitted phase")]:
        fig.text(0.036, y, label, rotation=90, ha="center", va="center", weight="bold", color=MUTED, fontsize=10.6)
    for y, label in [(0.168, "Phase order"), (0.139, "Raw angles"), (0.112, "Leakage")]:
        fig.text(0.026, y, label, ha="left", color=MUTED, fontsize=10.3)
    for j, (m, title, subtitle) in enumerate(columns):
        mid = 0.196 + j * 0.221
        fig.text(mid, 0.875, title, ha="center", fontsize=12.5, weight="bold", color=INK)
        fig.text(mid, 0.852, subtitle, ha="center", fontsize=9.3, color=MUTED)
        fit, meta = read(seed, m, "mixed")
        a = fit["phase"]
        sign, shift = alignment(a, t)
        xyz = fit["xyz"][:, :3]
        bound = np.linalg.norm(xyz - xyz.mean(0), axis=1).max() * 1.02
        for r, (y, values) in enumerate([(0.627, t), (0.414, grad), (0.201, (sign * a + shift) % TAU)]):
            ax = fig.add_axes([mid - 0.105, y, 0.21, 0.213])
            cloud(ax, xyz, values, bound, tilt=33, yaw=24, continuous=r == 1)
        for y, label in [(0.168, "rank"), (0.139, "native"), (0.112, "leakage")]:
            value = f"{meta[label]:.2%}" if label == "leakage" else f"{meta[label]:.3f}"
            fig.text(
                mid, y, value, ha="center", fontsize=11.2, weight="bold" if label == "rank" else "normal", color=INK
            )
    lines = [
        "Raw angles measure mean cosine agreement with true phase after a global rotation and optional reversal (1 is perfect). Phase order repeats this using circular ranks.",
        "Leakage is the reduction in held-out gradient prediction error from a sine and cosine of the ranked phase. Lower is better. A negative value means a worse fit than the mean.",
        "Each column shows the first three coordinates, equally scaled within the cloud. Only the colours change between rows. Adjusted PCA uses negative binomial residuals.",
    ]
    for i, line in enumerate(lines):
        fig.text(0.026, 0.07 - 0.022 * i, line, color=MUTED, fontsize=8.65)
    for ext in ("png", "pdf"):
        fig.savefig(FOLDER / f"{tag}.{ext}", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    for seed in (19001, 19002, 19003):
        mixed_plate(seed, f"mixed-{seed}")
