"""Shuffle each gene independently to assess structure beyond matched marginals."""

import argparse

import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist

from .fitters import expression, principal_components
from .run import tasks
from .statistics import diameter_score
from .storage import FITS, HERE, INPUTS, WORK, save_npz, sha256

CONTROLS = ("circle_small", "mixed_small", "arc", "shuffle")
N = 99


def scores_from_counts(counts, original=None):
    depth = counts.sum(1)
    keep = depth > 0
    pcs = principal_components(expression(counts[keep], depth[keep]))
    diag = ripser(pcs, coeff=3)["dgms"][1]
    lifetimes = np.sort(np.diff(diag, axis=1).ravel())[::-1]
    if original is not None and not np.array_equal(lifetimes, original):
        raise ValueError("Recomputed lifetimes differ from the fitted coordinate")
    return diameter_score(lifetimes, pdist(pcs).max()), int(keep.sum())


def sources():
    return {f"{k}.py": sha256(HERE / f"{k}.py") for k in ("ring_nulls", "fitters", "statistics")}


def compute(key):
    counts = INPUTS / f"{key}.npz"
    fit = FITS / key / "chunter.npz"
    path = WORK / "nulls" / f"{key}.npz"
    group, number = key.rsplit("_", 1)
    seed = 61000 + int(number) + 1000 * CONTROLS.index(group)
    guard = {"counts": sha256(counts), "fit": sha256(fit), "seed": seed, **sources()}
    if path.exists():
        with np.load(path) as data:
            if not all(data[k].item() == v for k, v in guard.items()) or len(data["scores"]) != N + 1:
                raise RuntimeError(f"Stale null draws for {key}")
        return
    with np.load(counts) as data, np.load(fit) as model:
        S, original = data["S"], model["lifetimes"]
        if not np.array_equal(S.sum(1), data["depth"]):
            raise ValueError("Depth mismatch")
    rng = np.random.default_rng(seed)
    scores = [scores_from_counts(S, original)]
    for _ in range(N):
        scores.append(scores_from_counts(rng.permuted(S, axis=0)))
    result, n = map(np.array, zip(*scores))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite ring score")
    save_npz(path, scores=result, cells=n, **guard)
    print("Checked", key, N, "permutations", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=20)
    opts = parser.parse_args()
    for i in range(opts.start, opts.stop):
        for panel in CONTROLS:
            compute(tasks(panel)[i])
