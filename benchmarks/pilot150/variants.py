"""Count transformations, weighting of filtration time, and graph variants for the 150-gene pilot."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from ..fitters import principal_components
from .local import move


def matched_scale(pts, ref):
    # Rescale arbitrary new coordinate systems to the reference RMS radius for the phase solver.
    x = pts - pts.mean(0)
    return x * np.sqrt((ref * ref).sum() / (x * x).sum())


def gene_transform(a, kind):
    y = a.astype(float)
    total = y.sum(1, keepdims=True)
    if kind.startswith("fixed"):
        # Diagnostic under a constant sampling depth. Real assays often have depth variation.
        factor = np.ones_like(total)
        kind = kind[5:]
    elif kind.startswith("robust"):
        # Pool log counts to limit sensitivity to a few exceptionally large entries.
        factor = np.exp(np.log1p(y).mean(1, keepdims=True))
        factor /= factor.mean()
        kind = kind[6:]
    else:
        factor = total / np.mean(total)
    rate = y.sum(0) / factor.sum()
    mu = factor * rate
    if kind == "sqrt":
        return np.sqrt(y / factor)
    if kind == "log":
        return np.log1p(y / factor)
    if kind == "logz":
        log = np.log1p(y / factor)
        return log / np.maximum(log.std(0), 1e-10)
    if kind == "log10kz":
        log = np.log1p(y * 1e4 / total)
        return log / np.maximum(log.std(0), 1e-10)
    if kind == "pearson":
        return np.clip((y - mu) / np.sqrt(mu + mu**2 / 100), -np.sqrt(len(y)), np.sqrt(len(y)))
    phi = np.maximum(((y - mu) ** 2 - mu).sum(0) / (mu**2).sum(0), 0.0)
    if kind == "nb":
        return (y - mu) / np.sqrt(mu + phi * mu**2)
    if kind == "score":
        return (y - mu) / (1 + phi * mu)
    if kind == "asinh":
        p = np.maximum(phi, 1e-8)
        return 2 * np.arcsinh(np.sqrt(p * (y + 3 / 8) / factor)) / np.sqrt(p)
    raise ValueError(kind)


def dtm_weights(base, k):
    # k includes the point itself. GUDHI weighted Rips convention, p=1, doubled radius.
    dist = cKDTree(base).query(base, k=k)[0]
    w = np.sqrt(np.mean(dist**2, axis=1))
    d = squareform(pdist(base))
    wd = np.maximum(d + w[None, :] + w[:, None], 2 * np.maximum(w[None, :], w[:, None]))
    # Delayed vertex birth has no effect on H1 before the vertex has an incident edge.
    np.fill_diagonal(wd, 0.0)
    return wd


def other_geometry(counts, method, x, base):
    if method.startswith("dtm_"):
        return base, dtm_weights(base, int(method.split("_")[1]))
    if method.startswith("gene_"):
        _, kind, *mods = method.split("_")
        y = gene_transform(counts, kind)
        space = matched_scale(principal_components(y), base)
        if not mods:
            return space, None
        if mods[0] in ("normal", "mean", "plane"):
            return move(
                space, int(mods[1]), int(mods[2]), dimensions={"normal": 1, "plane": 2, "mean": 0}[mods[0]]
            ), None
        if mods[0] == "dtm":
            return space, dtm_weights(space, int(mods[1]))
        from .graphs import graph_embedding

        return graph_embedding(space, "_".join(mods), base), None
    from .graphs import graph_embedding

    if method.startswith(("magic_", "global_")):
        from .graphs import impute

        return impute(counts, method), None
    return graph_embedding(base, method, base), None
