"""Predefined 2D projections and a label-free plane choice for the 3,000-cell phase diagnostic."""

import numpy as np

from ..projection import polar
from .data import gradient, truth
from .gallery import read
from .generate import EVALUATION
from .jobs import DIFFUSION, PRIMARY
from .records import angular

PLANES = ((0, 1), (0, 2), (1, 2))
AXES = ("12", "13", "23")


def directions(x):
    """Include all three pairs. Pick one by relative spread of radius, without simulated labels."""
    radii = np.array([np.hypot(x[:, i], x[:, j]) for i, j in PLANES])
    chosen = int(np.argmin(radii.std(axis=1) / radii.mean(axis=1)))
    angles = [polar(x[:, ij]) for ij in PLANES]
    for label, p in zip(AXES, angles):
        yield label, label, p
    yield "radius", AXES[chosen], angles[chosen]


def collect():
    for seed in EVALUATION:
        for panel in ("cycle", "mixed"):
            ref = truth(seed)
            grad = gradient(seed) if panel == "mixed" else None
            for method in ("base", "gene_robustnb", PRIMARY, DIFFUSION):
                x = read(seed, method, panel)[0]["xyz"]
                for label, axes, p in directions(x):
                    yield {
                        "split": "evaluation",
                        "cells": 3000,
                        "genes": 150 if panel == "cycle" else 300,
                        "panel": panel,
                        "seed": seed,
                        "method": method,
                        "projection": label,
                        "axes": axes,
                        **angular(p, ref, grad),
                    }


def export():
    from ..statistics import bootstrap_means
    from .tables import group, summaries, write

    rows = list(collect())
    write("projections_by_draw.csv", rows)
    pairs = []
    fitted = {(seed, panel): read(seed, PRIMARY, panel)[1] for seed in EVALUATION for panel in ("cycle", "mixed")}
    for key, subset in group(rows, "panel", "method", "projection"):
        for field in ("native", "rank", "leakage") if key["panel"] == "mixed" else ("native", "rank"):
            diff = np.array([fitted[r["seed"], r["panel"]][field] - r[field] for r in subset])
            if len(diff) != 20:
                raise ValueError("Incomplete pairs")
            pairs.append(
                {
                    **key,
                    "target": PRIMARY,
                    "measure": field,
                    **bootstrap_means(diff),
                    "median": np.median(diff),
                    "better": int((diff < 0).sum() if field == "leakage" else (diff > 0).sum()),
                }
            )
    write("projection_pairs.csv", pairs)
    write(
        "projection_summary.csv",
        ({"projection": key["projection"], **s} for key, r in group(rows, "projection") for s in summaries(r)),
    )


if __name__ == "__main__":
    export()
