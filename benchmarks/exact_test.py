"""Independent exhaustive check of the common stage-label test from the saved predictions."""

from itertools import combinations, islice, permutations
from math import factorial

import numpy as np
import pandas as pd
from scipy.linalg.blas import sgemm
from scipy.stats import rankdata

from .evaluate import write_csv
from .phase_metrics import TAU
from .run import CORE, tasks
from .statistics import holm, triplet_signs
from .storage import OUT

TARGETS = (*CORE, "pc1", "dpt")


def compression(k):
    """Parity(a,b,c) = q_ab + q_bc - q_ac for three distinct time ranks.

    q_ab equals +1 when the new rank of a is less than that of b, otherwise -1.
    The observed signs, including any ties, enter as fixed weights.
    """
    pairs = list(combinations(range(k), 2))
    triples = list(combinations(range(k), 3))
    matrix = np.zeros((len(triples), len(pairs)), np.int32)
    for idx, (a, b, c) in enumerate(triples):
        matrix[idx, pairs.index((a, b))] = 1
        matrix[idx, pairs.index((b, c))] = 1
        matrix[idx, pairs.index((a, c))] = -1
    return np.asarray(pairs).T, matrix


def assignments(k, block=16384):
    """Fix stage zero by rotation and retain one representative per reversal pair."""
    iterator = (order for order in permutations(range(1, k)) if order[0] < order[-1])
    while batch := list(islice(iterator, block)):
        yield np.column_stack((np.zeros(len(batch), dtype=np.int16), np.asarray(batch, dtype=np.int16)))


def exact(signs, stages):
    """Input shape is methods × refits × triples. Return integer histogram per method."""
    m, r, t = signs.shape
    (i, j), matrix = compression(stages)
    if t != len(matrix) or not np.isin(signs, [-1, 0, 1]).all() or 3 * t >= 2**24:
        raise ValueError("Invalid signed triple array")
    weights = np.einsum("mrt,tk->kmr", signs, matrix, dtype=np.int32).reshape(len(i), -1)
    observed = np.abs(signs.sum(axis=2, dtype=np.int32)).sum(1)
    histogram = np.zeros((m, r * t + 1), dtype=np.int64)
    for ranks in assignments(stages):
        q = np.where(ranks[:, i] < ranks[:, j], 1, -1)
        # Integer coefficients. Even the absolute sum of every intermediate
        # is <= 3*t, well inside the exact integer range of single precision.
        products = sgemm(1, q.astype(np.float32), weights.astype(np.float32))
        values = products.astype(np.int32)
        if not np.array_equal(values, products) or np.max(np.abs(values)) > t:
            raise ValueError("Invalid parity products")
        summed = np.abs(values.reshape(-1, m, r)).sum(2)
        for idx, x in enumerate(summed.T):
            histogram[idx] += np.bincount(x, minlength=r * t + 1)
    if not (histogram.sum(1) == factorial(stages - 1) // 2).all():
        raise ValueError("Incomplete permutation enumeration")
    return observed, histogram


def read_signs(ref, est, method):
    panels = []
    for key in tasks("prostate"):
        stage = ref[f"{key}__stage"]
        linear = method in ("dpt", "pc1")
        name = "pca" if method == "pc1" else method
        field = "linear" if linear else "phase"
        x = est[f"{key}__{name}__{field}"]
        angle = TAU * (rankdata(x if linear else x % TAU) - 1) / len(x)
        a = np.bincount(stage, weights=np.sin(angle))
        b = np.bincount(stage, weights=np.cos(angle))
        panels.append(np.arctan2(a, b))
    return triplet_signs(np.stack(panels))


def run(root):
    with np.load(root / "references.npz") as ref, np.load(root / "estimates.npz") as est:
        cube = np.stack([read_signs(ref, est, name) for name in TARGETS])
    obs, hists = exact(cube, 11)
    mc = pd.read_csv(root / "stage_tests.csv")
    mc = mc[(mc.panel == "prostate") & (mc.scale == "rank")].set_index("method")
    scores = 0.5 + np.arange(hists.shape[1]) / (2 * (hists.shape[1] - 1))
    rows = []
    for name, s, h in zip(TARGETS, obs, hists):
        if not np.isclose(mc.loc[name, "agreement"], scores[s], rtol=0, atol=1e-10):
            raise ValueError("Mismatch with recorded stage test")
        tail = h[s:].sum()
        rows.append(
            {
                "method": name,
                "agreement": scores[s],
                "null_mean": np.average(scores, weights=h),
                "representatives": h.sum(),
                "at_least_observed": tail,
                "exact_p": tail / h.sum(),
                "sampled_p": mc.loc[name, "p"],
            }
        )
    for row, adjusted in zip(rows, holm([z["exact_p"] for z in rows if z["method"] in CORE])):
        row["exact_holm_4"] = adjusted
    write_csv(root / "prostate_exact.csv", pd.DataFrame(rows))
    write_csv(root / "exact_histogram.csv", pd.DataFrame({"agreement": scores, **dict(zip(TARGETS, hists))}))


if __name__ == "__main__":
    run(OUT)
