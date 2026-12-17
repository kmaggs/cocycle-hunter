"""Analysis functions shared across datasets. All angles are radians."""

from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist

from .phase_metrics import TAU, rank_phase


def wrap(angle):
    """Signed shortest displacement, on [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % TAU - np.pi


def orientation(estimate, reference):
    """One sign, chosen solely from the strength of the cell alignment."""
    a, b = rank_phase(estimate), rank_phase(reference)
    return 1 if abs(np.mean(np.exp(1j * (a - b)))) >= abs(np.mean(np.exp(1j * (a + b)))) else -1


def phase_diagnostics(angle):
    ordered = np.sort(np.asarray(angle) % TAU)
    gaps = np.diff(ordered, append=ordered[0] + TAU)
    return {
        "native_resultant": abs(np.exp(1j * ordered).mean()),
        "largest_gap_rad": gaps.max(),
        "tie_fraction": 1 - np.unique(ordered).size / len(ordered),
        "close_fraction": float((gaps <= 1e-6).mean()),
        "rounded_tie_fraction": 1 - np.unique(np.round(ordered, 6)).size / len(ordered),
    }


def harmonic_fit(angle, values, covariates=None):
    """Estimate the peak angle and amplitude of a first harmonic for each column."""
    angle = np.asarray(angle)
    x = np.column_stack((np.ones(len(angle)), np.cos(angle), np.sin(angle)))
    if covariates is not None:
        x = np.column_stack((x, covariates))
    coef, _, rank, _ = np.linalg.lstsq(x, values, rcond=None)
    if rank < x.shape[1]:
        raise ValueError("Harmonic fit is rank deficient")
    return np.arctan2(coef[2], coef[1]), np.hypot(coef[1], coef[2])


def distance_correlation(angle, arc, block=256):
    """Biased distance correlation using full centered pairwise distances in row blocks."""
    x = np.column_stack((np.cos(angle), np.sin(angle)))
    y = np.asarray(arc)[:, None]
    n = len(x)
    if n != len(y) or n < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Invalid paired observations")
    rows = np.empty((2, n))
    terms = np.zeros(3)
    for start in range(0, n, block):
        sl = slice(start, start + block)
        a, b = cdist(x[sl], x), cdist(y[sl], y)
        rows[:, sl] = a.sum(1), b.sum(1)
        terms += [np.einsum("ij,ij->", p, q) for p, q in ((a, a), (a, b), (b, b))]
    for i, (u, v) in enumerate(((0, 0), (0, 1), (1, 1))):
        terms[i] += rows[u].mean() * rows[v].mean() - 2 * np.mean(rows[u] * rows[v])
    if terms[0] <= 0 or terms[-1] <= 0:
        raise ValueError("Distance correlation requires variation")
    return np.sqrt(np.clip(terms[1] / np.sqrt(terms[0] * terms[2]), 0, 1))


def ridge_readout(features, outcomes, folds):
    """Pooled five-fold fractional error reduction versus training means, per outcome block."""
    x = np.asarray(features, dtype=float)
    widths = [np.asarray(y).reshape(len(x), -1).shape[1] for y in outcomes]
    y = np.column_stack(outcomes)
    err, base = np.zeros(y.shape[1]), np.zeros(y.shape[1])
    for f in np.unique(folds):
        test = folds == f
        train = ~test
        sd = x[train].std(0)
        scaled = (x - x[train].mean(0)) / np.where(sd > 1e-12, sd, 1)
        cent = y - y[train].mean(0)
        a = scaled[train]
        gram = np.einsum("ij,ik->jk", a, a)
        coef = np.linalg.solve(gram + len(a) * np.eye(a.shape[1]), np.einsum("ij,ik->jk", a, cent[train]))
        residual = cent[test] - np.einsum("ij,jk->ik", scaled[test], coef)
        err += (residual**2).sum(0)
        base += (cent[test] ** 2).sum(0)
    cuts = np.cumsum(widths)[:-1]
    return [1 - u.sum() / v.sum() for u, v in zip(np.split(err, cuts), np.split(base, cuts))]


def diameter_score(lifetimes, diameter):
    """The dyadic H1 score. An empty H1 diagram has no persistent signal."""
    lengths = np.sort(np.asarray(lifetimes, dtype=float))[::-1]
    if not np.isfinite(diameter) or diameter <= 0 or np.any(lengths < 0) or not np.isfinite(lengths).all():
        raise ValueError("Bad diagram or scale")
    if not lengths.size:
        return 0.0
    noise = np.sum(np.ldexp(lengths[1:], -np.arange(1, len(lengths))))
    return (lengths[0] - noise) / (diameter * np.sqrt(3) / 2)


def bootstrap_means(values, seed=59001, replicates=10000):
    """Bootstrap independent simulation draws. Supply already paired differences where needed."""
    x = np.asarray(values)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Use at least two finite draws")
    samples = np.random.default_rng(seed).choice(x, size=(replicates, len(x)))
    lo, hi = np.quantile(samples.mean(1), [0.025, 0.975])
    return {"n": len(x), "mean": x.mean(), "lower": lo, "upper": hi}


def triplet_signs(theta, tolerance=1e-10):
    """+1 if a→b→c counterclockwise, -1 if reversed, 0 on ties, along the last axis."""
    theta = np.asarray(theta, dtype=float)
    if theta.shape[-1] < 3 or not np.isfinite(theta).all():
        raise ValueError("Expected at least three finite stage angles")
    a, b, c = np.array(list(combinations(range(theta.shape[-1]), 3))).T
    ab = (theta[..., b] - theta[..., a]) % TAU
    ac = (theta[..., c] - theta[..., a]) % TAU
    bc = np.abs(ab - ac)
    tied = np.minimum.reduce((ab, ac, bc, TAU - ab, TAU - ac, TAU - bc)) <= tolerance
    return np.where(tied, 0, np.sign(ac - ab)).astype(np.int8)


def triplet_score(theta):
    signs = triplet_signs(theta)
    return (1 + np.abs(signs.mean(axis=-1))) / 2


def permutation_signs(stages=11, permutations=19999, seed=59002):
    """Assign whole stages to random time ranks. Use the same table for every refit."""
    rng = np.random.default_rng(seed)
    assignments = rng.permuted(np.broadcast_to(np.arange(stages), (permutations, stages)), axis=1)
    return triplet_signs(TAU * assignments / stages)


def stage_test(directions, permutations):
    """Common stage permutations, one sign per refit, ties half, plus-one Monte Carlo p."""
    signs = triplet_signs(directions)
    if signs.ndim != 2 or signs.shape[1] != permutations.shape[1]:
        raise ValueError("Use a draws × stages matrix and compatible permutation table")
    # Each relabeling changes the parity of a subset of triples. Use integer sums
    # for exact handling of equal test statistics after the global reversal.
    sums = np.einsum("ij,kj->ik", permutations, signs, dtype=np.int32)
    null = np.abs(sums).sum(axis=1)
    observed = np.abs(signs.sum(axis=1)).sum()
    scale = 2 * signs.size
    return {
        "agreement": 0.5 + observed / scale,
        "null_mean": 0.5 + null.mean() / scale,
        "null_95": 0.5 + np.quantile(null, 0.95) / scale,
        "permutations": len(null),
        "null_ge": int((null >= observed).sum()),
        "p": (1 + int((null >= observed).sum())) / (len(null) + 1),
    }


def holm(p):
    p = np.asarray(p, float)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid p values")
    ix = np.argsort(p)
    out = np.empty_like(p)
    out[ix] = np.minimum(1, np.maximum.accumulate(p[ix] * np.arange(len(p), 0, -1)))
    return out
