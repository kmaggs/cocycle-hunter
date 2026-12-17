"""Common evaluations for cyclic orderings. All angles are in radians."""

import numpy as np
from scipy.stats import rankdata

TAU = 2 * np.pi


def _vector(values, name):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a finite vector of at least three values")
    return x


def _angles(values):
    x = _vector(values, "phase") % TAU
    if np.allclose(np.exp(1j * x), np.exp(1j * x[0]), rtol=0, atol=1e-12):
        raise ValueError("Constant phase has no circular ordering")
    return x


def order_to_phase(order):
    """Map a permutation of input row indices in cyclic order to per-input-row angles."""
    indices = np.asarray(order)
    if (
        indices.ndim != 1
        or indices.size < 3
        or indices.dtype.kind not in "iu"
        or not np.array_equal(np.sort(indices), np.arange(indices.size))
    ):
        raise ValueError("Expected a permutation of 0 through n-1 for at least three cells")
    phase = np.empty(indices.size)
    phase[indices] = TAU * np.arange(indices.size) / indices.size
    return phase


def rank_phase(values):
    """Remove spacing information, preserving ties by their mean rank."""
    x = _angles(values)
    return TAU * (rankdata(x) - 1) / len(x)


def circular_agreement(estimate, reference, *, ranks=True):
    """Mean resultant length of phase differences, allowing either orientation.

    The modulus removes a global rotation. Use ranks=False to assess angular
    spacing as well as order. This is not a test for the existence of a cycle.
    """
    transform = rank_phase if ranks else _angles
    a, b = transform(estimate), transform(reference)
    if a.shape != b.shape:
        raise ValueError("Estimate and reference must cover the same cells in the same order")
    return max(float(abs(np.mean(np.exp(1j * (a - sign * b))))) for sign in (-1, 1))


def harmonic_gain(phase, target, folds, *, covariates=None):
    """Fractional reduction in out-of-fold squared error from adding one harmonic.

    Supply a prespecified scalar target excluded from phase fitting and integer
    fold IDs. Baseline predictors are an intercept and optional numeric columns.
    Only the regression is cross-fitted, not the supplied phases. Negative gains
    are retained. Reject unidentified fits instead of assigning them a score.
    """
    angle = _angles(phase)
    y = _vector(target, "target")
    group = np.asarray(folds)
    if y.shape != angle.shape or group.shape != angle.shape or group.dtype.kind not in "iu":
        raise ValueError("Provide one target and one integer fold ID per phase")
    if len(np.unique(group)) < 2:
        raise ValueError("Use at least two folds")
    y = y - y.mean()  # Intercepts absorb any constant offset.
    baseline = np.ones((len(y), 1))
    if covariates is not None:
        x = np.asarray(covariates, dtype=float)
        if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all():
            raise ValueError("Covariates must be a finite cells-by-predictors matrix")
        baseline = np.column_stack((baseline, x))
    full = np.column_stack((baseline, np.sin(angle), np.cos(angle)))
    errors = np.zeros(2)
    for fold in np.unique(group):
        test = group == fold
        for i, design in enumerate((baseline, full)):
            coef, _, rank, _ = np.linalg.lstsq(design[~test], y[~test], rcond=None)
            if rank < design.shape[1]:
                raise ValueError("Rank-deficient training design")
            residual = y[test] - np.sum(design[test] * coef, axis=1)
            errors[i] += np.sum(residual**2)
    if errors[0] <= np.finfo(float).eps * np.sum(y**2):
        raise ValueError("Baseline leaves no variation to explain")
    return float(1 - errors[1] / errors[0])
