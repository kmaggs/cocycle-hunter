"""Compare the origin-based polar angle against existing cHunter arrays on draw 19001."""

import csv

import matplotlib.pyplot as plt
import numpy as np

from .embedding import DIRECTORY, arc90
from .embedding_views import CYCLE, INK, MUTED
from .example_views import aligned, half_inputs, inputs
from .phase_metrics import TAU, circular_agreement
from .storage import save_npz


def polar(xyz):
    if not np.isfinite(xyz).all() or (np.hypot(xyz[:, 0], xyz[:, 1]) == 0).any():
        raise ValueError("Missing, infinite or undefined polar direction")
    return np.arctan2(xyz[:, 1], xyz[:, 0])


def records():
    rows = []
    data = {}
    for n, src in [(150, half_inputs()), (300, inputs())]:
        for name, xyz, phase, t, ids in src:
            if name not in ("pca", "pcmap"):
                continue
            p = polar(xyz)
            key = name + str(n)
            if not data:
                data.update(row_id=ids, true=t)
            np.testing.assert_array_equal(t, data["true"])
            np.testing.assert_array_equal(ids, data["row_id"])
            data[key + "_xyz"] = xyz
            for method, a in (("polar", p), ("chunter", phase)):
                data[key + "_" + method] = a
                rows.append(
                    {
                        "genes": n,
                        "space": name,
                        "method": method,
                        "cells": len(ids),
                        "native": circular_agreement(a, t, ranks=False),
                        "rank": circular_agreement(a, t),
                        "arc90_deg": arc90(a),
                        "minimum_projected_radius": float(np.hypot(*xyz[:, :2].T).min()),
                    }
                )
    return data, rows


def plate(data, *, overhead=False):
    fig = plt.figure(figsize=(10.5, 6.5), facecolor="white")

    def text(x, y, s, size=10, bold=False, align="left", color=INK):
        fig.text(x, y, s, fontsize=size, weight="bold" if bold else "normal", ha=align, color=color)

    text(0.032, 0.941, "D1–D2 angle and cHunter on the same diffusion map", 16, True)
    view = "Looking down D3" if overhead else "Oblique view"
    text(
        0.032,
        0.896,
        f"Isolated cycle   /   {view}   /   PC1–3 graph   /   3,000 cells   /   Draw 19001",
        10,
        color=MUTED,
    )
    bar = fig.add_axes([0.786, 0.903, 0.161, 0.014])
    bar.imshow(np.arange(512)[None, :], aspect="auto", cmap=CYCLE)
    bar.set_axis_off()
    text(0.779, 0.897, "0", 9, align="right")
    text(0.954, 0.897, "2π", 9)
    xs = [0.304, 0.579, 0.854]
    for x, h in zip(xs, ["Simulated phase", "Angle in D1–D2", "cHunter on D1–D3"]):
        text(x, 0.831, h, 11.4, True, "center")
    t = data["true"]
    for i, n in enumerate([150, 300]):
        key = f"pcmap{n}"
        xyz = data[key + "_xyz"]
        bottom = 0.494 - 0.382 * i
        text(0.032, bottom + 0.171, f"{n} genes", 13, True)
        text(0.032, bottom + 0.113, "Same cells", 10, color=MUTED)
        for j, (x, a) in enumerate(zip(xs, [t, data[key + "_polar"], data[key + "_chunter"]])):
            ax = fig.add_axes([x - 0.132, bottom, 0.264, 0.314], projection="3d", proj_type="ortho")
            ax.set_box_aspect(np.ptp(xyz, axis=0), zoom=1.39)
            ax.view_init(*((90, -90) if overhead else (58, -66)))
            ax.scatter(
                *xyz.T,
                c=t if j == 0 else aligned(a, t),
                s=3.6,
                cmap=CYCLE,
                vmin=0,
                vmax=TAU,
                depthshade=False,
                rasterized=True,
                alpha=0.8,
                edgecolors="none",
            )
            ax.set_axis_off()
            if j:
                text(
                    x,
                    bottom - 0.017,
                    f"Angle  {circular_agreement(a, t, ranks=False):.3f}    ·    Rank  {circular_agreement(a, t):.3f}",
                    9.9,
                    True,
                    "center",
                )
    text(
        0.032,
        0.023,
        "Colors show original angles after a global rotation and possible reversal. Both scores compare each estimate to simulated phase.",
        9.1,
        color=MUTED,
    )
    return fig


if __name__ == "__main__":
    data, rows = records()
    save_npz(DIRECTORY / "projection.npz", **data)
    with (DIRECTORY / "projection.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for overhead, name in [(False, "projection"), (True, "projection-overhead")]:
        fig = plate(data, overhead=overhead)
        fig.savefig(DIRECTORY / (name + ".png"), dpi=114)
        plt.close(fig)
        print("Saved", name, flush=True)
