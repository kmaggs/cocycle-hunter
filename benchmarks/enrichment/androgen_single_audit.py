"""Post-hoc audit of the denominator of the ring score on the saved smoothed clouds."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from ..regeneration import STAGES
from ..statistics import diameter_score
from .androgen import DRAWS
from .androgen_single import DESIGN, OUT
from .androgen_single_views import INPUTS, geometry
from .androgen_stages import PANELS, SIZES


def measure(x, h, trace, stage):
    """Do the ends of the cloud's diameter belong to the representative path?"""
    n = len(x)
    distances = pdist(x)
    maximum = distances.argmax()
    diameter = distances[maximum]
    starts = np.cumsum(np.r_[0, np.arange(n - 1, 0, -1)])
    i = np.searchsorted(starts, maximum, side="right") - 1
    j = i + 1 + maximum - starts[i]
    np.testing.assert_allclose(np.linalg.norm(x[i] - x[j]), diameter)
    span = pdist(x[trace]).max()
    life = h[:, 1] - h[:, 0]
    contrast = diameter_score(life, 1.0) * np.sqrt(3) / 2
    return {
        "diameter": diameter,
        "longest": life.max(),
        "contrast": contrast,
        "path_diameter": span,
        "path_fraction": span / diameter,
        "contrast_over_path_diameter": contrast / span,
        "a": i,
        "b": j,
        "stage_a": STAGES[stage[i]],
        "stage_b": STAGES[stage[j]],
        "a_on_path": i in trace,
        "b_on_path": j in trace,
    }


def audit():
    records = []
    with np.load(DESIGN) as g:
        for p, n, d, (label, study) in product(PANELS, SIZES, DRAWS, INPUTS):
            x, h, ring, trace, _ = geometry(study, p, d, n, "local")
            measures = measure(x, h, trace, g["stage"][DRAWS.index(d), :n])
            np.testing.assert_allclose(
                measures["path_fraction"] * measures["contrast_over_path_diameter"] * 2 / np.sqrt(3), ring
            )
            records.append({"genes": p, "cells": n, "draw": d, "input": label, "ring": float(ring), **measures})
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "diameters.csv", index=False)
    return frame


if __name__ == "__main__":
    f = audit()
    print(f[f.genes == 93].round(3).to_string(index=False))
    print(
        f.groupby(["genes", "cells", "input"])[["ring", "path_fraction", "contrast_over_path_diameter"]]
        .median()
        .round(3)
        .to_string()
    )
