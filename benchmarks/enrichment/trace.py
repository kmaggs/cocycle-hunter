"""Locate the longest interval on the cloud without using stage labels."""

import numpy as np
from ripser import ripser
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..storage import save_npz
from .androgen import DRAWS, HERE
from .coverage import require


def trace(x, stored):
    result = ripser(x, coeff=3, maxdim=1, do_cocycles=True)
    h = result["dgms"][1]
    np.testing.assert_array_equal(stored, h[np.lexsort(h.T)])
    life = h[:, 1] - h[:, 0]
    top = np.argmax(life)
    require(np.sum(life == life[top]) == 1, "Tied top lifetimes")
    birth, death = h[top]
    d = result["dperm2all"].astype(np.float32)
    edges = np.argwhere(np.triu(d == birth, k=1))
    require(len(edges) == 1, "Tied births")
    i, j = edges[0]
    # Join the endpoints of the birth edge through strictly earlier edges.
    _, prev = dijkstra(csr_matrix(np.where(d < birth, d, 0)), directed=False, indices=i, return_predecessors=True)
    path = [int(j)]
    while path[-1] != i:
        nxt = prev[path[-1]]
        require(nxt >= 0 and len(path) < len(x), "Missing path")
        path.append(int(nxt))
    path = np.array(path)
    # Verify nonzero pairing with Ripser's representative over F3.
    u, v, w = result["cocycles"][1][top].T
    cochain = np.zeros(d.shape, dtype=np.int8)
    cochain[u, v] = w
    cochain[v, u] = -w
    require(d[u, v].min() >= birth and np.all(d[path, np.roll(path, -1)] <= birth), "Invalid filtration")
    pairing = cochain[path, np.roll(path, -1)].sum() % 3
    require(pairing != 0 and birth < death, "Zero pairing")
    return path


def main():
    out = {}
    with np.load(HERE / "fits/0000.npz") as data:
        for draw in DRAWS:
            for lab in ("before", "after"):
                key = f"{draw}_{lab}"
                x = data["cloud_" + key]
                path = trace(x, data["h_" + key])
                out[key] = path
                print(key, len(path), "vertices", x[path].min(0), x[path].max(0))
    save_npz(HERE / "traces.npz", **out)


if __name__ == "__main__":
    main()
