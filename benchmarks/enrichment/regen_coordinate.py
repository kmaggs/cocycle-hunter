"""Weighted cHunter coordinates for the smoothed early-regeneration cell-cycle clouds."""

import argparse

import numpy as np
from scipy.sparse.csgraph import connected_components

from ..pilot150.low_memory import top_class
from ..storage import save_npz
from .coverage import require
from .early_hvg import OUT as SOURCE
from .early_hvg import SIZES

OUT = SOURCE / "phase"


def fit(panel):
    import chunter as ch

    key = panel + "_full_after"
    with np.load(SOURCE / "geometry.npz") as g:
        points = g[key]
        h = g[key + "_h"]
        trace = g[key + "_trace"]
    require(points.shape == (6065, 3), "Wrong cohort")
    ph = top_class(points, max_cells=6065)
    require(ph is not None, "Ambiguous class or distance rounding")
    np.testing.assert_array_equal(ph["dgms"][1], h)
    top = np.argmax(h[:, 1] - h[:, 0])
    eps = h[top].mean()
    d = ph["dperm2all"]
    components, labels = connected_components(d <= eps, directed=False)
    component = labels[trace[0]]
    require(np.all(labels[trace] == component), "Disconnected path")
    supported = labels == component
    c = ph["cocycles"][1][top].copy()
    print(panel, eps, components, supported.sum(), len(c), "cocycle entries", flush=True)
    # Same weighted solve as chunter.circular on the three supplied PCs, alpha 0.2.
    u = ch.weighted_circular_coordinate(
        ph, ripser_result=True, weight_ft=ch.weight_ft_0(k=3, alpha=0.2), return_aux=True
    )[1]
    require(np.all(np.isfinite(u)), "Non-finite phase")
    phase = np.where(supported, u % 1, np.nan)
    steps = np.diff(phase[np.r_[trace, trace[0]]])
    winding = np.sum((steps + 0.5) % 1 - 0.5)
    require(np.isclose(abs(winding), 1.0), "Leading loop failed winding check")
    save_npz(
        OUT / (panel + ".npz"), phase=phase, solution=u, supported=supported, cocycle=c, epsilon=eps, winding=winding
    )
    print(panel, "winding", winding, "range", np.nanmin(phase), np.nanmax(phase), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=SIZES)
    fit(parser.parse_args().panel)
