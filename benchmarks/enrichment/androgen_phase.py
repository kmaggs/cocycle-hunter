"""Recover and validate weighted cHunter angles for every observed all-stage fit."""

import gc
import time
from itertools import product

import numpy as np
from ripser import ripser
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform

from ..pilot150.low_memory import top_class
from ..storage import save_npz, sha256
from .androgen import DRAWS
from .androgen_grid import ARCHIVED, file_for
from .androgen_stages import CACHE, PANELS, SIZES
from .coverage import require
from .early_hvg import loop_path

PHASES = CACHE / "phases"


def key_for(panel, draw, n, pipe):
    return f"p{panel}_{draw}_{n}_{pipe}"


def select_class(points, h):
    """The full H1 diagram identifies the top interval. Only its cocycle is needed."""
    life = h[:, 1] - h[:, 0]
    top = life.argmax()
    require((life == life[top]).sum() == 1, "Nonunique longest interval")
    eps = h[top].mean()
    active = ((h[:, 0] <= eps) & (eps < h[:, 1])).sum()
    if active == 1 and len(points) > 1100:
        ph = top_class(points, max_cells=max(SIZES))
        if ph is not None:
            np.testing.assert_array_equal(ph["dgms"][1], h)
            return ph, top, active, "lune"
    # Ripser reduction through this death has every interval ending at or before it.
    # Restrict the cocycle lookup to the exact birth/death pair from the full calculation.
    d = squareform(pdist(points))
    limit = float(np.nextafter(np.float32(h[top, 1]), np.float32(np.inf)))
    raw = ripser(d, coeff=3, distance_matrix=True, do_cocycles=True, thresh=limit)
    diag = raw["dgms"][1]
    finite = diag[np.isfinite(diag[:, 1])]
    np.testing.assert_array_equal(finite[np.lexsort(finite.T)], h[h[:, 1] <= limit])
    ix = np.flatnonzero((diag == h[top]).all(1))
    require(len(ix) == 1, "Top Ripser class mismatch")
    c = [None] * len(h)
    c[top] = raw["cocycles"][1][ix.item()]
    return {"dperm2all": d, "dgms": [None, h], "cocycles": [None, c]}, top, active, "ripser"


def recover(x, h):
    import chunter as ch

    ph, top, active, engine = select_class(x, h)
    eps = h[top].mean()
    d = ph["dperm2all"]
    c = ph["cocycles"][1][top].copy()
    i, j, v = c.T
    a = np.zeros((len(x), len(x)), np.int8)
    a[i, j], a[j, i] = v, -v
    path = loop_path(d.astype(np.float32), h, a)
    require(len(path) >= 3, "No verified representative")
    pairing = int(a[path, np.roll(path, -1)].sum() % 3)
    del a
    components, labels = connected_components(d <= eps, directed=False)
    ok = labels == labels[path[0]]
    require(ok[path].all() and pairing != 0, "Trace outside leading component")
    solution = ch.weighted_circular_coordinate(
        ph, ripser_result=True, weight_ft=ch.weight_ft_0(k=3, alpha=0.2), return_aux=True
    )[1]
    require(np.isfinite(solution).all(), "Invalid solution")
    phase = np.where(ok, solution % 1, np.nan)
    steps = np.diff(phase[np.r_[path, path[0]]])
    winding = float(((steps + 0.5) % 1 - 0.5).sum())
    require(np.isclose(abs(winding), 1), "Winding check failed")
    return {
        "phase": phase,
        "solution": solution,
        "support": ok,
        "trace": path,
        "cocycle": c,
        "components": components,
        "active": active,
        "eps": eps,
        "engine": np.array(engine),
        "pairing": pairing,
        "winding": winding,
    }


def one(panel, draw, n, pipe, study=ARCHIVED):
    start = time.monotonic()
    key = key_for(panel, draw, n, pipe)
    out = study.cache / "phases" / (key + ".npz")
    layer, state = study.pipes[pipe]
    file = file_for(panel, draw, n, layer, 0, study)
    digest = sha256(file)
    if out.exists():
        with np.load(out) as g:
            require(g["input_hash"].item() == digest, "Changed input")
        return
    with np.load(file) as f:
        require(f["source"].item() == sha256(study.out / "inputs.json"), "Swapped design")
        x, h = f[state], f[state + "_h"]
    print("Starting", key, flush=True)
    data = recover(x, h)
    save_npz(out, input_hash=np.array(digest), **data)
    print(
        "Verified",
        key,
        int(data["support"].sum()),
        "trace",
        len(data["trace"]),
        data["engine"],
        round(time.monotonic() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    PHASES.mkdir(exist_ok=True, parents=True)
    for spec in product(DRAWS, SIZES, PANELS, ("both", "local", "magic", "log")):
        draw, n, panel, pipe = spec
        one(panel, draw, n, pipe)
        gc.collect()
