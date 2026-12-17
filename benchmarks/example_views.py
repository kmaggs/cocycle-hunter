"""Single-draw 3D views of the same original and modified geometries."""

import json

import matplotlib.pyplot as plt
import numpy as np

from .embedding import DIRECTORY, alignment, arc90
from .embedding_views import CYCLE, INK, MUTED, PALETTE, render_html
from .phase_metrics import TAU, circular_agreement, rank_phase
from .storage import HERE, sha256

TITLES = {
    "pca": "Principal components",
    "pcmap": "Diffusion map on PC1–3",
    "original": "Effective resistance",
    "map": "Diffusion map on RNA",
    "diffusion": "Smoothed resistance",
    "density": "Filtered resistance",
}
SUBS = {
    "pca": "First three PCs",
    "pcmap": "Neighbors in PC1–3",
    "original": "Three graph modes",
    "map": "Neighbors in 300 genes",
    "diffusion": "Half step to 10 neighbors",
    "density": "Densest 90% retained",
}


def inputs():
    cycle = DIRECTORY / "cycle.npz"
    with np.load(cycle) as f:
        src = dict(f)

    def checked(stem):
        path = DIRECTORY / (stem + ".npz")
        info = json.loads(path.with_suffix(".json").read_text())
        if info["input_sha256"] != sha256(cycle) or info["output_sha256"] != sha256(path):
            raise ValueError("Unexpected input")
        with np.load(path) as f:
            for k in ["true", "row_id"]:
                np.testing.assert_array_equal(src[k], f[k])
            return dict(f)

    mod = checked("one_example")
    dm = checked("diffusion_map")
    pc = checked("pc_diffusion")
    full = np.arange(len(src["true"]))
    for name in TITLES:
        if name == "pcmap":
            xyz, phase, rows = pc["xyz"], pc["phase"], full
        elif name == "map":
            xyz, phase, rows = dm["xyz"], dm["phase"], full
        elif name == "pca":
            xyz, phase, rows = src["pca"], src["pca_phase"], full
        else:
            xyz, phase, rows = (mod[name + "_" + k] for k in ("xyz", "phase", "rows"))
        yield name, xyz, phase, src["true"][rows], src["row_id"][rows]


def aligned(a, b):
    sign, shift = alignment(a, b)
    return (sign * a + shift) % TAU


def half_inputs():
    path = DIRECTORY / "half_panel.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    if sha256(path) != meta["output_sha256"] or meta["genes"] != 150 or meta["cells"] != 3000:
        raise ValueError("Wrong half panel")
    with np.load(path) as data, np.load(DIRECTORY / "cycle.npz") as ref:
        for k in ("true", "row_id"):
            np.testing.assert_array_equal(data[k], ref[k])
        for k in ("pca", "pcmap"):
            yield k, data[k], data[k + "_phase"], data["true"], data["row_id"]


def interactive(*, genes=False):
    source = list(inputs())
    density_ids = next(ids for name, _, _, _, ids in source if name == "density")
    titles = TITLES
    if genes:
        source = [a for a in source if a[0] in ("pca", "pcmap")]
        source.extend((name + "150", *arrays) for name, *arrays in half_inputs())
        titles = {
            "pca150": "PCA · 150 genes",
            "pcmap150": "PC1–3 diffusion · 150 genes",
            "pca": "PCA · 300 genes",
            "pcmap": "PC1–3 diffusion · 300 genes",
        }
    cases = {}
    for case in ("all",) if genes else ("all", "kept"):
        data = {}
        for name, xyz, phase, t, ids in source:
            if case == "all" and name == "density":
                continue
            if case == "kept":
                sel = np.isin(ids, density_ids)
                xyz, phase, t, ids = xyz[sel], phase[sel], t[sel], ids[sel]
                np.testing.assert_array_equal(ids, density_ids)
            if not data:
                data = {
                    "genes": 300,
                    "columns": 300,
                    "cells": len(t),
                    "id": ids.tolist(),
                    "truth": t.round(7).tolist(),
                    "draw": "19001",
                }
            np.testing.assert_array_equal(ids, data["id"])
            np.testing.assert_array_equal(t.round(7), data["truth"])
            data[name] = {
                "xyz": xyz.round(10).tolist(),
                "native": aligned(phase, t).round(7).tolist(),
                "rank": aligned(rank_phase(phase), rank_phase(t)).round(7).tolist(),
                "metrics": {
                    "resultant": float(abs(np.exp(1j * phase).mean())),
                    "arc90": arc90(phase),
                    "rank": circular_agreement(phase, t),
                    "native": circular_agreement(phase, t, ranks=False),
                },
            }
        cases[case] = data
    return render_html({"cases": cases, "colors": PALETTE, "single": titles, "genes": genes})


def panel(visible, stem, *, overhead=False, half=False):
    n = len(visible)
    h = 1.68 + n * 2.28
    fig = plt.figure(figsize=(11, h), facecolor="white")

    def label(x, y, s, sz=10, bold=False, color=INK, ha="left"):
        fig.text(x, 1 - y / h, s, color=color, fontsize=sz, weight="bold" if bold else "normal", ha=ha)

    title = "Looking along the third axis of each 3D fit" if overhead else "One simulated cycle in 3D"
    label(0.03, 0.35, title, 17, True)
    label(
        0.03,
        0.63,
        f"{150 if half else 300} genes  /  Spliced RNA  /  Draw 19001  /  A shared camera angle and phase scale",
        10,
        False,
        MUTED,
    )
    legend = fig.add_axes([0.765, 1 - 0.43 / h, 0.185, 0.099 / h])
    legend.imshow(np.arange(512)[None, :], aspect="auto", cmap=CYCLE)
    legend.set_axis_off()
    label(0.75, 0.44, "0", 9, ha="right")
    label(0.958, 0.44, "2π", 9)
    centers = [0.369, 0.618, 0.867]
    for x, s in zip(centers, ["Simulated phase", "Original cHunter angles", "Circular ranks"]):
        label(x, 1.04, s, 11, True, ha="center")
    source = half_inputs() if half else inputs()
    for i, (k, xyz, p, t, _) in enumerate(
        sorted((a for a in source if a[0] in visible), key=lambda z: visible.index(z[0]))
    ):
        start = 1.06 + i * 2.28
        label(0.03, start + 0.55, TITLES[k], 11.5, True)
        label(0.03, start + 0.81, SUBS[k], 10, False, MUTED)
        label(0.03, start + 1.06, f"{len(p):,} cells", 10, False, MUTED)
        label(0.03, start + 1.48, f"90% of angles in {arc90(p):.2f}°", 10, True)
        for j, (x, col) in enumerate(zip(centers, [t, aligned(p, t), aligned(rank_phase(p), rank_phase(t))])):
            ax = fig.add_axes([x - 0.122, 1 - (start + 2.00) / h, 0.244, 1.97 / h], projection="3d", proj_type="ortho")
            ax.set_box_aspect(np.ptp(xyz, axis=0), zoom=1.38)
            ax.view_init(*((90, -90) if overhead else (58, -66)))
            ax.scatter(
                *xyz.T,
                c=col,
                s=3.3,
                cmap=CYCLE,
                vmin=0,
                vmax=TAU,
                depthshade=False,
                rasterized=True,
                alpha=0.79,
                edgecolors="none",
            )
            ax.set_axis_off()
            if j:
                label(x, start + 2.12, f"Agreement  {circular_agreement(p, t, ranks=j == 2):.3f}", 10, ha="center")
    label(
        0.03,
        h - 0.10,
        "Ranking spreads even very small angular differences over a full turn. Each plot shows every cell used in that fit.",
        9.5,
        False,
        MUTED,
    )
    fig.savefig(DIRECTORY / (stem + ".png"), dpi=108)
    if stem in {"single-example", "pc-diffusion-150"}:
        fig.savefig(
            HERE / "output" / "pdf" / (stem + ".pdf"), dpi=230, metadata={"CreationDate": None, "ModDate": None}
        )
    plt.close(fig)
    print("Rendered", stem, flush=True)


if __name__ == "__main__":
    panel(["pca", "pcmap"], "pc-diffusion-150", half=True)
    panel(["pca", "pcmap"], "pc-diffusion")
    panel(["pca", "pcmap"], "pc-diffusion-overhead", overhead=True)
    (HERE / "output" / "single-example.html").write_text(interactive())
    (HERE / "output" / "gene-count.html").write_text(interactive(genes=True))
    panel(["original", "map"], "diffusion-coordinates")
    panel(["diffusion", "density"], "local-changes")
    panel(list(TITLES), "single-example")
