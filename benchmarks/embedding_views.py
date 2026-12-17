"""Render orthographic projections and an offline, rotatable viewer of five measured examples."""

import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from .embedding import DIRECTORY, NAMES, alignment, arc90, load
from .phase_metrics import TAU, rank_phase
from .storage import HERE

HTML = HERE / "output" / "synthetic-3d.html"
PDF = HERE / "output" / "pdf" / "synthetic-3d.pdf"
PALETTE = ["#c6325e", "#d47202", "#82a20c", "#03935d", "#058cbd", "#4a54ba", "#9a3eb5", "#c6325e"]
INK = "#133044"
MUTED = "#466377"
CYCLE = LinearSegmentedColormap.from_list("cyclic", PALETTE)


def display_ranks(data, geometry):
    r = rank_phase(data[geometry + "_phase"])
    truth = rank_phase(data["true"])
    sign, shift = alignment(r, truth)
    return (sign * r + shift) % TAU


def plate(records, geometry, paired):
    """Use a fixed camera, the same colors and equal aspect in all three dimensions."""
    names = ("cycle_su", "mixture_su") if paired else ("cycle", "mixture", "switch")
    title = "Effective resistance" if geometry == "ef" else "Principal components"
    subtitle = (
        "Spliced + unspliced, two features per gene"
        if paired
        else "Spliced RNA in rows 1 and 2, switch counts in row 3"
    )
    height = 8.1 if paired else 10.9
    fig = plt.figure(figsize=(11, height), facecolor="white")

    def text(x, y, s, **options):
        fig.text(x, 1 - y / height, s, **options)

    text(0.035, 0.52, title + " in three dimensions", color=INK, fontsize=20, weight="bold")
    text(
        0.035,
        0.86,
        "First draws   /   " + subtitle + "   /   The mixture adds 300 gradient genes",
        color=MUTED,
        fontsize=10.6,
    )
    for j, h in enumerate(["Simulated phase", "cHunter  ·  original angles", "cHunter  ·  circular ranks"]):
        text(0.184 + j * 0.316, 1.39, h, color=INK, ha="center", weight="bold", fontsize=11.6)
    for i, key in enumerate(names):
        data, meta = records[key]
        coords = data[geometry]
        scores = meta[geometry]
        ranked = display_ranks(data, geometry)
        np.testing.assert_allclose(np.mean(np.cos(ranked - rank_phase(data["true"]))), scores["rank"], atol=1e-10)
        labels = [
            f"{NAMES[key.removesuffix('_su')]}  ·  {meta['genes']} genes  ·  {len(coords):,} cells",
            f"Agreement  {scores['native']:.3f}   ·   90% in {arc90(data[geometry + '_phase']):.2f}°",
            f"Agreement  {scores['rank']:.3f}",
        ]
        for j, color in enumerate([data["true"], data[geometry + "_display"], ranked]):
            bottom = 4.01 + 2.76 * i
            ax = fig.add_axes(
                [0.027 + j * 0.316, 1 - bottom / height, 0.314, 2.54 / height], projection="3d", proj_type="ortho"
            )
            ax.set_box_aspect(np.ptp(coords, axis=0), zoom=1.39)
            ax.view_init(58, -66)
            ax.scatter(
                *coords.T,
                s=5 if len(coords) > 600 else 11,
                c=color,
                vmin=0,
                vmax=TAU,
                cmap=CYCLE,
                alpha=0.77,
                edgecolors="none",
                depthshade=False,
                rasterized=True,
            )
            ax.set_axis_off()
            text(
                0.184 + j * 0.316,
                bottom + 0.06,
                labels[j],
                ha="center",
                color=INK,
                fontsize=9.1 if j == 0 else 9.7,
                weight="bold" if j == 0 else "normal",
            )
    ax = fig.add_axes([0.235, 0.89 / height, 0.53, 0.125 / height])
    ax.imshow(np.arange(512)[None, :], aspect="auto", cmap=CYCLE, extent=(0, TAU, 0, 1))
    ax.set_xticks(np.linspace(0, TAU, 5), ["0", "π/2", "π", "3π/2", "2π"])
    ax.set_yticks([])
    ax.tick_params(length=0, colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    text(0.20, height - 0.87, "Phase (rad)", ha="right", color=MUTED, fontsize=9.4)
    text(
        0.5,
        height - 0.27,
        "One rotation and possible reversal per view. Ranking can expand a narrow arc over a full turn.",
        ha="center",
        color=MUTED,
        fontsize=9.5,
    )
    return fig


def payload(records):
    """Keep full coordinates in NPZ. Round only display data for the browser."""
    output = {}
    for key, (data, meta) in records.items():
        case = {
            "cells": len(data["true"]),
            "genes": meta["genes"],
            "columns": meta["features"],
            "id": data["row_id"].tolist(),
            "truth": data["true"].round(7).tolist(),
            "draw": meta["key"].rsplit("_", 1)[1],
        }
        if "gradient" in data:
            case["gradient"] = data["gradient"].astype(float).round(7).tolist()
        for name in ("ef", "pca"):
            case[name] = {
                "xyz": data[name].round(10).tolist(),
                "native": data[name + "_display"].round(7).tolist(),
                "rank": display_ranks(data, name).round(7).tolist(),
                "metrics": {**meta[name], "arc90": arc90(data[name + "_phase"])},
            }
        output[key] = case
    return {"cases": output, "colors": PALETTE}


def markup(records):
    return render_html(payload(records))


def render_html(data):
    template = (HERE / "synthetic_view.html").read_text()
    token = "REPLACE_WITH_SYNTHETIC_DATA"
    if template.count(token) != 1:
        raise ValueError("Missing template slot")
    return template.replace(token, json.dumps(data, allow_nan=False, separators=(",", ":")))


def figures(records):
    PDF.parent.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True})
    with PdfPages(PDF, metadata={"Creator": "cHunter 3D examples", "CreationDate": None, "ModDate": None}) as pdf:
        for paired in (False, True):
            for space in ("ef", "pca"):
                fig = plate(records, space, paired)
                if space == "ef":
                    fig.savefig(DIRECTORY / ("both-layers.png" if paired else "first-view.png"), dpi=112)
                pdf.savefig(fig, dpi=260)
                plt.close(fig)


if __name__ == "__main__":
    data = load()
    figures(data)
    HTML.write_text(markup(data))
