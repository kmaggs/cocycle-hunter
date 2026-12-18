"""Graph constructions use only the supplied counts or PC scores."""

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

from ..fitters import expression, principal_components
from .variants import matched_scale


def walk(x, k, kind):
    distances, ids = cKDTree(x).query(x, k=k + 1)
    radius = distances[:, -1]
    ix = ids[:, 1:]
    if (distances[:, 1] <= 0).any():
        raise ValueError("Duplicate coordinates")
    rows = np.repeat(np.arange(len(x)), k)
    if kind == "binary":
        w = np.ones_like(ix, dtype=float)
    elif kind in {"adaptive", "density"}:
        w = np.exp(-(distances[:, 1:] ** 2) / (radius[:, None] * radius[ix]))
    else:
        raise ValueError(kind)
    A = csr_matrix((w.ravel(), (rows, ix.ravel())), shape=(len(x), len(x)))
    A = A.maximum(A.T)
    if connected_components(A, directed=False, return_labels=False) != 1 or A.diagonal().any():
        raise ValueError("Invalid graph")
    if kind == "density":
        qinv = diags(1 / np.asarray(A.sum(axis=1)).ravel())
        A = qinv @ A @ qinv
    deg = np.asarray(A.sum(axis=1)).ravel()
    return A, deg


def graph_embedding(points, method, ref):
    op, kind, k, steps, dims = method.split("_")
    k, steps, dims = map(int, (k, steps, dims))
    A, deg = walk(points, k, kind)
    h = deg ** (-0.5)
    S = diags(h) @ A @ diags(h)
    if op == "smooth":
        P = diags(1 / deg) @ A
        y = points.copy()
        for _ in range(steps):
            y = P @ y
        return y
    if op not in ("diff", "res"):
        raise ValueError(method)
    if dims == 0:
        # All modes, including the negative end of the symmetric random walk spectrum.
        vals, U = np.linalg.eigh(S.toarray())
        order = np.argsort(abs(vals))[::-1]
    else:
        v0 = np.random.default_rng(76101).standard_normal(len(points))
        vals, U = eigsh(S, k=dims + 1, which="LA", v0=v0, tol=1e-12)
        order = np.argsort(vals)[::-1]
    if abs(vals[order[0]] - 1) > 1e-9:
        raise ValueError("Stationary mode missing")
    modes = order[1:]
    vals = vals[modes]
    phi = U[:, modes] * h[:, None]
    scale = vals**steps if op == "diff" else vals / np.sqrt(1 - vals)
    coords = phi * scale[None, :]
    # Uniform sign convention for the display. No simulated labels are used.
    coords *= np.sign(coords[np.argmax(abs(coords), axis=0), np.arange(len(modes))])
    return matched_scale(coords, ref)


def impute(counts, method):
    import magic

    name, k, t, npc = method.split("_")
    target = counts[:, :150]
    if (name == "global") != (counts.shape[1] == 300):
        raise ValueError("Incorrect MAGIC input width")
    # Estimate the graph on the requested panel. Keep target normalization identical.
    z = expression(target, target.sum(1))
    graph_data = expression(counts, counts.sum(1))
    op = magic.MAGIC(
        knn=int(k), t=int(t), n_pca=int(npc), decay=1, solver="exact", n_jobs=1, random_state=76101, verbose=0
    )
    op.fit(graph_data)
    y = z.copy()
    for _ in range(int(t)):
        y = op.diff_op.dot(y)
    return principal_components(y)
