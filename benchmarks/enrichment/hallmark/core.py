"""One PC geometry, density filter and score for both pilot and pathway screen."""

import contextlib
import io
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform

from ...fitters import principal_components
from ...pilot150.low_memory import intervals
from ...statistics import diameter_score
from ..androgen import HERE
from ..androgen_phase import recover
from ..coverage import require
from ..ties import move

ROOT = Path(__file__).parent
CACHE = HERE / "hallmark"
DIMS = (2, 3, 5)
FILTERS = ("none", "pre02", "pre05", "post02", "post05")
SAMPLES = tuple(range(49001, 49011))
N = 1100
WINDOWS = ("all", "early")
REFS = ("Androgen Response", "G2-M Checkpoint", "E2F Targets", "Mitotic Spindle")
K_DENSITY = 15


def pcs(expression, dims=5):
    """Use the same orthogonal PC basis for all dimension comparisons."""
    n, p = expression.shape
    require(n > 20 and p >= 2 and np.isfinite(expression).all(), "Invalid expression")
    cloud = principal_components(expression, n=min(dims, p))
    require(np.isfinite(cloud).all(), "Invalid PCs")
    radii = np.linalg.norm(cloud, axis=0)
    rank = np.sum(radii > max(n, p) * np.finfo(float).eps * radii[0])
    return cloud[:, :rank].copy()


def keep_dense(x, percent):
    """Do not break ties in k-distance by index, including for coincident cells."""
    n = len(x)
    drop = n * percent // 100
    if not drop:
        return np.arange(n)
    d = cKDTree(x).query(x, k=[K_DENSITY + 1])[0].ravel()
    bound = np.partition(d, n - drop - 1)[n - drop - 1]
    return np.flatnonzero(d <= bound)


def smooth(base, method, untrimmed=None):
    require(method in FILTERS, "Unknown filter")
    n = len(base)
    k = n // 10
    ids = np.arange(n)
    if method.startswith("pre"):
        ids = keep_dense(base, int(method[-2:]))
        return move(base[ids], k, 6), ids
    x = move(base, k, 6) if untrimmed is None else untrimmed
    if method.startswith("post"):
        ids = keep_dense(x, int(method[-2:]))
        x = x[ids]
    return x, ids


def central_mask(x):
    """Descriptive only. Never used to remove cells."""
    r = np.linalg.norm(x - x.mean(axis=0), axis=1)
    return r < 0.5 * np.median(r)


def persistence(x):
    d = pdist(x)
    diameter = d.max()
    require(np.isfinite(diameter) and diameter > 0, "Degenerate point cloud")
    h, _ = intervals(squareform(d.astype(np.float32)), max_cells=6065)
    med = float(np.median(d, overwrite_input=True))
    del d
    life = h[:, 1] - h[:, 0]
    require((life > 0).all() and np.isfinite(life).all(), "Bad diagram")
    numerator = diameter_score(life, 1.0) * np.sqrt(3) / 2
    high = int(np.argmax(life)) if len(life) else None
    metrics = {
        "retained": len(x),
        "intervals": len(h),
        "diameter": float(diameter),
        "median_distance": med,
        "birth": float(h[high, 0]) if len(h) else np.nan,
        "death": float(h[high, 1]) if len(h) else np.nan,
        "longest": float(life.max(initial=0.0)),
        "contrast": float(numerator),
        "ring": diameter_score(life, diameter),
        "median_ring": diameter_score(life, np.sqrt(2) * med) if med > 0 else np.nan,
    }
    return h, metrics


def phase_fit(x, h):
    """Leave an unsupported or unverifiable coordinate unavailable, retaining the ring score."""
    if not len(h):
        return None, "empty H1"
    length = h[:, 1] - h[:, 0]
    if (length == length.max()).sum() > 1:
        return None, "tied longest intervals"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return recover(x, h), "ok"
    except ValueError as e:
        if str(e) not in {"Winding check failed", "No verified representative", "Trace outside leading component"}:
            raise
        return None, str(e)
