"""One cHunter fit including all H1 endpoints. Retain original solver and longest-bar rule."""

import numpy as np
from ripser import ripser
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..embedding import arc90
from ..phase_metrics import TAU, circular_agreement
from ..statistics import diameter_score


def fit(points, distances=None, *, use_reduction=False):
    import chunter as ch

    ph = None
    if use_reduction and distances is None:
        from .low_memory import top_class

        ph = top_class(points)
    engine = "ripser" if ph is None else "lune"
    if ph is None:
        if distances is None:
            ph = ripser(points, maxdim=1, coeff=3, do_cocycles=True)
        else:
            ph = ripser(distances, maxdim=1, coeff=3, do_cocycles=True, distance_matrix=True)
    d = ph["dperm2all"]
    diagram = ph["dgms"][1]
    if not len(diagram) or not np.isfinite(diagram).all():
        raise ValueError("No finite H1 diagram")
    order = np.argsort(diagram[:, 1] - diagram[:, 0])[::-1]
    eps = diagram[order[0]].mean()
    adj = csr_matrix(d <= eps)
    _, cc = connected_components(adj, directed=False)
    support = np.bincount(cc)[cc]
    diameter = d.max()
    coords = ch.weighted_circular_coordinate(
        ph, ripser_result=True, weight_ft=ch.weight_ft_0(k=3, alpha=0.2), return_aux=True
    )[1]
    phase = (coords % 1) * TAU
    if not np.isfinite(phase).all():
        raise ValueError("Invalid angles")
    return {
        "engine": np.array(engine),
        "h1": diagram,
        "phase": phase,
        "support": support,
        "diameter": diameter,
        "xyz": points,
    }


def measure(result, true=None):
    h = result["h1"]
    lengths = h[:, 1] - h[:, 0]
    order = np.argsort(lengths)[::-1]
    a = order[0]
    out = {
        "birth": h[a, 0],
        "death": h[a, 1],
        "top": lengths[a],
        "top_over_diameter": lengths[a] / float(result["diameter"]),
        "ratio": lengths[a] / lengths[order[1]] if len(h) > 1 else None,
        "ring": diameter_score(lengths, float(result["diameter"])),
        "support": float(np.max(result["support"]) / len(result["phase"])),
        "isolated": int(np.sum(result["support"] == 1)),
        "arc90": arc90(result["phase"]),
    }
    if true is not None:
        for k, ranks in [("native", False), ("rank", True)]:
            try:
                out[k] = circular_agreement(result["phase"], true, ranks=ranks)
            except ValueError:
                if not np.allclose(np.exp(1j * result["phase"]), np.exp(1j * result["phase"][0]), atol=1e-12, rtol=0):
                    raise
                out[k] = None
    return out
