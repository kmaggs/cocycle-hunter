"""Apply the exploratory axis choice from the 3,000-cell study to the 600-cell fits."""

import numpy as np

from ..statistics import bootstrap_means
from . import confirmation as c
from . import fresh, tables
from .projections import directions
from .records import angular, require


def collect():
    for seed in fresh.DRAWS:
        with np.load(fresh.ARCHIVE / f"{seed}.npz") as src:
            for panel in ("cycle", "mixed"):
                grad = (src["gradient"], src["folds"]) if panel == "mixed" else None
                for method in c.METHODS:
                    with np.load(c.path_for(seed, panel, method)) as a:
                        for label, axes, p in directions(a["xyz"]):
                            yield {
                                "split": "confirmation",
                                "cells": 600,
                                "genes": src[panel].shape[1],
                                "panel": panel,
                                "seed": seed,
                                "method": method,
                                "projection": label,
                                "axes": axes,
                                **angular(p, src["true"].astype(float), grad),
                            }


def export():
    lookup = {
        (int(r["seed"]), r["panel"], r["method"]): r
        for r in tables.read("phase_by_draw.csv")
        if r["split"] == "confirmation"
    }
    rows = list(collect())
    require(len(rows) == 4000, "Incomplete 600-cell projection grid")
    for r in rows:
        if r["projection"] == "12":
            ref = lookup[r["seed"], r["panel"], "polar_" + r["method"]]
            for k in ("native", "rank"):
                np.testing.assert_allclose(r[k], float(ref[k]), atol=1e-12)
    pairs = []
    for key, subset in tables.group(rows, "panel", "method", "projection"):
        require([r["seed"] for r in subset] == list(fresh.DRAWS), key)
        for field in ("native", "rank", "leakage") if key["panel"] == "mixed" else ("native", "rank"):
            diff = np.array([float(lookup[r["seed"], r["panel"], c.STRONG][field]) - r[field] for r in subset])
            pairs.append(
                {
                    **key,
                    "target": c.STRONG,
                    "measure": field,
                    **bootstrap_means(diff),
                    "median": np.median(diff),
                    "better": int((diff < 0).sum() if field == "leakage" else (diff > 0).sum()),
                }
            )
    tables.write("projections_600_by_draw.csv", rows)
    tables.write("projection_600_pairs.csv", pairs)
    tables.write(
        "projection_600_summary.csv",
        (
            {"projection": key["projection"], **s}
            for key, r in tables.group(rows, "projection")
            for s in tables.summaries(r)
        ),
    )


if __name__ == "__main__":
    export()
