"""Compare two angle estimators on fixed arrays with independent phase and gradient colors."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .embedding import DIRECTORY
from .embedding_views import CYCLE, INK, MUTED, PALETTE, render_html
from .example_views import aligned
from .phase_metrics import TAU, circular_agreement, harmonic_gain, rank_phase
from .projection import plate as isolated_plate
from .projection import records
from .storage import HERE, sha256


def mixed(half=False):
    path = DIRECTORY / ("mixed_half.npz" if half else "mixed_projection.npz")
    meta = json.loads(path.with_suffix(".json").read_text())
    if sha256(path) != meta["output_sha256"] or sha256(DIRECTORY / "mixture.npz") != meta["input_sha256"]:
        raise ValueError("Mixed inputs differ")
    with np.load(path) as z:
        return dict(z), meta["results"]


def mixed_table():
    rows = []
    for size in (150, 300):
        src, stats = mixed(size == 150)
        for space in ("pca", "pcmap"):
            for method in ("polar", "chunter"):
                key = space + "_" + method
                row = stats[key]
                rows.append(
                    {
                        "draw": 19001,
                        "cycle_genes": size,
                        "gradient_genes": size,
                        "cells": len(src["true"]),
                        "space": space,
                        "method": method,
                        "native": row["native"],
                        "rank": row["agreement"],
                        "gradient_gain_native": row["arc_native"],
                        "gradient_gain_rank": row["arc_gain"],
                        "gradient_dcor_rank": row["arc_dcor"],
                        "arc90_deg": row["arc90_deg"],
                    }
                )
    return rows


def save_mixed_table():
    rows = mixed_table()
    with (DIRECTORY / "mixed_projection.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def interactive():
    panels = {"mixture": mixed(), "mixture150": mixed(half=True)}
    isolated, _ = records()
    for label in ("row_id", "true"):
        for mixture, _ in panels.values():
            np.testing.assert_array_equal(mixture[label], isolated[label])
    for label in ("gradient", "folds"):
        np.testing.assert_array_equal(panels["mixture"][0][label], panels["mixture150"][0][label])
    cases = {}
    for key, label, g in [
        ("mixture150", "Cycle + gradient · 150 + 150", 300),
        ("mixture", "Cycle + gradient · 300 + 300", 600),
        ("cycle", "Isolated cycle · 300", 300),
        ("half", "Isolated cycle · 150", 150),
    ]:
        has_gradient = key in panels
        src, stats = panels[key] if has_gradient else (isolated, None)
        panel = {
            "label": label,
            "cells": len(src["true"]),
            "draw": "19001",
            "id": src["row_id"].tolist(),
            "genes": g,
            "columns": g,
        }
        if has_gradient:
            panel["gradient"] = src["gradient"].astype(float).round(7).tolist()
        for mode in ("rank", "native"):

            def transform(values, spacing=mode):
                return rank_phase(values) if spacing == "rank" else values

            t = transform(src["true"])
            group = {"truth": t.round(7).tolist()}
            for geom in ("pcmap", "pca"):
                suffix = geom + ("" if has_gradient else str(g))
                r = {}
                item = {"xyz": src[suffix + "_xyz"].round(10).tolist(), "metrics": r}
                for method in ("polar", "chunter"):
                    name = suffix + "_" + method
                    a = transform(src[name])
                    item[method] = aligned(a, t).round(7).tolist()
                    r[method] = circular_agreement(a, t, ranks=False)
                    if has_gradient:
                        score = harmonic_gain(a, src["gradient"], src["folds"])
                        r.setdefault("gain", {})[method] = score
                        np.testing.assert_allclose(score, stats[name]["arc_gain" if mode == "rank" else "arc_native"])
                        np.testing.assert_allclose(r[method], stats[name]["agreement" if mode == "rank" else "native"])
                group[geom] = item
            panel[mode] = group
        cases[key] = panel
    return render_html(
        {
            "colors": PALETTE,
            "projection": {"pcmap": "Diffusion map on PC1–3", "pca": "Principal components"},
            "cases": cases,
        }
    )


def plate(data, scores, *, overhead=False):
    fig = plt.figure(figsize=(12, 6.75), facecolor="white")

    def text(x, y, s, size=10, bold=False, ha="left", color=INK):
        fig.text(x, y, s, fontsize=size, weight="bold" if bold else "normal", ha=ha, color=color)

    ng = len(data["genes"]) // 2 if "genes" in data else 300
    text(0.027, 0.94, "Mixed cycle and independent gradient", 17, True)
    text(
        0.027,
        0.895,
        f"{ng} cycle genes + {ng} gradient genes   /   3,000 cells   /   Spliced RNA   /   Draw 19001",
        10,
        color=MUTED,
    )
    xs = [0.257, 0.466, 0.675, 0.884]
    for x, title in zip(xs, ["True phase", "True gradient", "Polar angle", "cHunter"]):
        text(x, 0.819, title, 11.7, True, "center")
    for x, map_, start, end in [(0.669, CYCLE, "Phase  0", "2π"), (0.861, "viridis", "Gradient  0", "1")]:
        b = fig.add_axes([x, 0.936, 0.097, 0.012])
        b.imshow(np.arange(512)[None, :], aspect="auto", cmap=map_)
        b.set_axis_off()
        text(x - 0.005, 0.934, start, 8.6, ha="right")
        text(x + 0.104, 0.934, end, 8.6)
    t = data["true"]
    for i, (k, title) in enumerate([("pcmap", "Diffusion map"), ("pca", "PCA")]):
        xyz = data[k + "_xyz"]
        bot = 0.502 - 0.365 * i
        text(0.027, bot + 0.177, title, 12.4, True)
        text(0.027, bot + 0.128, ("Graph on PC1–3" if i == 0 else "PC1–3"), 9.7, color=MUTED)
        for j, x in enumerate(xs):
            grad = j == 1
            tag = k + "_" + ("polar" if j == 2 else "chunter")
            col = data["gradient"] if grad else t if j == 0 else aligned(data[tag], t)
            ax = fig.add_axes([x - 0.102, bot, 0.204, 0.299], projection="3d", proj_type="ortho")
            ax.set_box_aspect(np.ptp(xyz, axis=0), zoom=1.4)
            ax.view_init(*((90, -90) if overhead else (58, -66)))
            ax.scatter(
                *xyz.T,
                c=col,
                s=3.5,
                cmap="viridis" if grad else CYCLE,
                vmin=0,
                vmax=1 if grad else TAU,
                depthshade=False,
                rasterized=True,
                alpha=0.8,
                edgecolors="none",
            )
            ax.set_axis_off()
            if j > 1:
                score = scores[tag]
                dims = ("D1–D2" if j == 2 else "D1–D3") if i == 0 else ("PC1–2" if j == 2 else "PC1–3")
                text(x, bot - 0.009, f"{dims}   ·   Rank  {score['agreement']:.3f}", 9.8, True, "center")
                text(x, bot - 0.040, f"Gradient gain  {100 * score['arc_gain']:.1f}%", 9.7, False, "center", MUTED)
    text(
        0.027,
        0.024,
        "Colors show original angles. Higher rank agreement means better cycle recovery. Lower gradient gain means less prediction of the unrelated gradient.",
        9,
        color=MUTED,
    )
    return fig


if __name__ == "__main__":
    save_mixed_table()
    (HERE / "output" / "projection.html").write_text(interactive())
    isolated, _ = records()
    with PdfPages(HERE / "output/pdf/projection.pdf", metadata={"CreationDate": None, "ModDate": None}) as pdf:
        for half, stem in [(True, "mixed-projection-150"), (False, "mixed-projection")]:
            data, stats = mixed(half)
            for top, suffix in [(False, ""), (True, "-overhead")]:
                fig = plate(data, stats, overhead=top)
                fig.savefig(DIRECTORY / (stem + suffix + ".png"), dpi=111)
                pdf.savefig(fig, dpi=220)
                plt.close(fig)
        for top in (False, True):
            fig = isolated_plate(isolated, overhead=top)
            pdf.savefig(fig, dpi=220)
            plt.close(fig)
