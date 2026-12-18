"""Matched within-gene permutation benchmark on the original reduced panels."""

import argparse
import time

import numpy as np
from filelock import FileLock, Timeout
from gudhi.sklearn.rips_persistence import RipsPersistence
from ripser import ripser
from scipy.spatial.distance import pdist, squareform

from ..ring_nulls import CONTROLS, N, sources
from ..statistics import diameter_score
from ..storage import FITS, INPUTS, WORK, save_npz, sha256
from .data import BASE
from .geometry import prepare

CONDITIONS = ("shuffle", "arc", "circle_small", "mixed_small")
METHODS = ("base", "gene_robustnb_normal_30_3", "gene_robustnb_diff_binary_20_8_24", "gene_robustnb_normal_60_6")
SEEDS = tuple(range(19001, 19021))
FOLDER = BASE / "permutation"
RIPS = RipsPersistence(
    homology_dimensions=1, input_type="full distance matrix", num_collapses=0, homology_coeff_field=3, n_jobs=1
)


def diagram(xyz, check=False):
    d = pdist(xyz)
    matrix = squareform(d).astype(np.float32)
    h = RIPS.fit_transform([matrix])[0].astype(float)
    if not np.isfinite(h).all():
        raise ValueError("Unexpected infinite H1 feature")
    h = h[np.lexsort(h.T)]
    if check:
        direct = ripser(xyz, coeff=3, maxdim=1)["dgms"][1]
        np.testing.assert_array_equal(h, direct[np.lexsort(direct.T)])
    return h, d.max()


def baseline(name):
    g, num = name.rsplit("_", 1)
    seed = 61000 + int(num) + 1000 * CONTROLS.index(g)
    with np.load(WORK / "nulls" / f"{name}.npz") as a:
        guard = dict(
            **sources(), counts=sha256(INPUTS / f"{name}.npz"), fit=sha256(FITS / name / "chunter.npz"), seed=seed
        )
        if any(a[k].item() != v for k, v in guard.items()) or len(a["scores"]) != N + 1 or np.any(a["cells"] != 600):
            raise ValueError("Unexpected archived benchmark")
        return seed, a["scores"]


def pvalue(scores):
    if len(scores) != N + 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid null draws")
    return (1 + int(np.sum(scores[1:] >= scores[0]))) / (N + 1)


def trial(name, method, file):
    t = time.monotonic()
    seed, old = baseline(name)
    path = INPUTS / f"{name}.npz"
    with np.load(path) as data:
        S = data["S"]
    if S.shape != (600, 300 if name.startswith("mixed") else 150):
        raise ValueError("Wrong panel")
    rng = np.random.default_rng(seed)
    scores = []
    diagrams = []
    diameters = []
    for i in range(N + 1):
        x = S if i == 0 else rng.permuted(S, axis=0)
        if (x.sum(1) <= 0).any():
            raise ValueError("Zero depth")
        xyz, dist = prepare(x, method)
        if dist is not None or len(xyz) != 600:
            raise ValueError("Expected 600 Euclidean points")
        h, diameter = diagram(xyz, check=i in (0, 1))
        if not i:
            original = xyz
        scores.append(diameter_score(h[:, 1] - h[:, 0], diameter))
        diagrams.append(h)
        diameters.append(diameter)
    scores = np.array(scores)
    if method == "base":
        if pvalue(old) != pvalue(scores):
            raise ValueError(f"Reproduction changed the p-value of {name}")
        print("Maximum reference difference", float(abs(old - scores).max()), flush=True)
    save_npz(
        file,
        scores=scores,
        h1=np.concatenate(diagrams).astype(np.float32),
        offsets=np.cumsum([0] + [len(h) for h in diagrams]),
        diameters=np.array(diameters),
        xyz=original,
        seed=seed,
        name=name,
        method=method,
        source=sha256(path),
    )
    print("Checked", name, method, round(time.monotonic() - t, 2), "s", flush=True)


def run(methods):
    FOLDER.mkdir(parents=True, exist_ok=True)
    for number in SEEDS:
        for group in CONDITIONS:
            name = f"{group}_{number}"
            for method in methods:
                file = FOLDER / f"{name}_{method}.npz"
                if file.is_file():
                    continue
                try:
                    with FileLock(str(file.with_suffix(".lock")), timeout=0):
                        if not file.exists():
                            trial(name, method, file)
                except Timeout:
                    continue


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("methods", nargs="*", help="Choose one or more of " + ", ".join(METHODS))
    args = p.parse_args()
    if not set(args.methods).issubset(METHODS):
        p.error("Unknown recipe")
    run(args.methods or METHODS)
