"""Score only the paired androgen pilot and its matched controls. Cache every fit."""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.spatial.distance import pdist, squareform

from ..fitters import principal_components
from ..pilot150.low_memory import intervals
from ..statistics import diameter_score
from ..storage import save_npz, sha256
from .androgen import DRAWS
from .androgen_stages import CACHE, OUT, PANELS, SIZES, B
from .coverage import require
from .ties import move

PIPES = {"log": ("log", "before"), "local": ("log", "after"), "magic": ("magic", "before"), "both": ("magic", "after")}


class Study(NamedTuple):
    """Share the original sample and control design across expression transforms."""

    out: Path
    cache: Path
    pipes: dict[str, tuple[str, str]]

    @property
    def observed_count(self):
        return len(PANELS) * len(DRAWS) * len(SIZES) * len(self.pipes)

    @property
    def layers(self):
        return tuple(dict.fromkeys(layer for layer, state in self.pipes.values()))


ARCHIVED = Study(OUT, CACHE, PIPES)
LAYERS = ARCHIVED.layers
FITS = CACHE / "fits"


def file_for(panel, draw, n, layer, i, study=ARCHIVED):
    return study.cache / "fits" / f"p{panel}_{draw}_{n}_{layer}_{i:03d}.npz"


def initialize(study):
    global POS, SETS, X, DESIGN, ACTIVE
    ACTIVE = study
    with np.load(OUT / "design.npz") as g:
        POS = dict(zip(DRAWS, g["pos"], strict=True))
        SETS = {p: g[f"genes{p}"] for p in PANELS}
    X = {name: np.load(study.cache / (name + ".npy"), mmap_mode="r") for name in study.layers}
    DESIGN = sha256(study.out / "inputs.json")


def fit(job):
    p, draw, n, layer, i = job
    cols = SETS[p][i]
    file = file_for(*job, study=ACTIVE)
    if file.exists():
        with np.load(file) as a:
            require(a["source"].item() == DESIGN, "Stale cache")
            np.testing.assert_array_equal(a["cols"], cols)
            return 0.0, float(a["before_ring"]), float(a["after_ring"])
    start = time.monotonic()
    x = np.ascontiguousarray(X[layer][np.ix_(cols, POS[draw][:n])].T, dtype=float)
    require(np.isfinite(x).all() and x.shape == (n, p), "Invalid panel matrix")
    xyz = principal_components(x)
    result = {"source": np.array(DESIGN), "cols": cols}
    for state in ("before", "after"):
        y = xyz if state == "before" else move(xyz, n // 10, 6)
        d = pdist(y)
        h, _ = intervals(squareform(d.astype(np.float32)), max_cells=max(SIZES))
        diameter = d.max()
        del d
        score = diameter_score(h[:, 1] - h[:, 0], diameter)
        require(np.isfinite(score) and np.isfinite(h).all() and (h[:, 1] > h[:, 0]).all(), "Bad persistence")
        result[state] = y
        result[state + "_h"] = h
        result[state + "_diameter"] = diameter
        result[state + "_ring"] = score
    save_npz(file, **result)
    return time.monotonic() - start, result["before_ring"], result["after_ring"]


def run(workers, observed=False, study=ARCHIVED):
    (study.cache / "fits").mkdir(exist_ok=True, parents=True)
    meta = json.loads((study.out / "inputs.json").read_text())
    require(sha256(OUT / "design.npz") == meta["design"], "Stale design")
    for layer in study.layers:
        require(sha256(study.cache / (layer + ".npy")) == meta[layer + "_hash"], "Stale matrix")
    start = time.monotonic()
    with ProcessPoolExecutor(
        workers, mp_context=mp.get_context("spawn"), initializer=initialize, initargs=(study,)
    ) as pool:
        for ids in [range(1)] if observed else [range(1), range(1, B + 1)]:
            specs = [
                (p, draw, n, layer, i) for i, draw, n, p, layer in product(ids, DRAWS, SIZES, PANELS, study.layers)
            ]
            jobs = {pool.submit(fit, spec): spec for spec in specs}
            for count, f in enumerate(as_completed(jobs), 1):
                elapsed, before, after = f.result()
                print(
                    time.strftime("%H%M%S"),
                    count,
                    len(jobs),
                    *jobs[f],
                    round(before, 6),
                    round(after, 6),
                    round(elapsed, 2),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--observed", action="store_true")
    args = parser.parse_args()
    run(args.workers, args.observed)
