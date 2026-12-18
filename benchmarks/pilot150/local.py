"""Normal-plane and isotropic mean shifts with simultaneous updates and Gaussian neighbourhood weights."""

import numpy as np
from scipy.spatial import cKDTree


def move(points, neighbors, passes, step=0.5, dimensions=1, *, tangent_neighbors=None, fixed_graph=False):
    def neighborhood(x, k):
        dist, idx = cKDTree(x).query(x, k=k + 1)
        if np.any(dist[:, 1] <= 0):
            raise ValueError("Coincident points in local fit")
        w = np.exp(-0.5 * (dist[:, 1:] / dist[:, -1:]) ** 2)
        return idx[:, 1:], w / w.sum(axis=1, keepdims=True)

    def local_average(x, idx, w):
        return np.einsum("ni,nij->nj", w, x[idx])

    x = points.copy()
    for i in range(passes):
        if not i or not fixed_graph:
            ids, w = neighborhood(x, neighbors)
        shift = local_average(x, ids, w) - x
        if dimensions:
            if not i or not fixed_graph:
                idx, wt = neighborhood(x, tangent_neighbors) if tangent_neighbors else (ids, w)
            y = x[idx] - local_average(x, idx, wt)[:, None, :]
            cov = np.einsum("ni,nij,nik->njk", wt, y, y)
            basis = np.linalg.eigh(cov)[1][:, :, -dimensions:]
            proj = np.einsum("ni,nij->nj", shift, basis)
            shift -= np.einsum("nj,nij->ni", proj, basis)
        x += step * shift
    return x
