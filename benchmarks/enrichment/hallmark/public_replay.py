"""Reproduce all 1,000 primary scores with GEO and frozen panel definitions alone."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd

from ...fitters import expression
from ...geo_counts import COUNT_HASH, extract
from ...luminal import population
from ...prostate import ANNOTATIONS, COUNTS, LABEL_HASH
from ...storage import DOWNLOADS, sha256
from ..coverage import require
from .core import CACHE, SAMPLES, WINDOWS, pcs, persistence, smooth
from .prepare import samples as paired
from .screen import OUTPUT, design, genes, samples

FOLDER = CACHE / "public"


def inputs():
    counts, labels = DOWNLOADS / COUNTS, DOWNLOADS / ANNOTATIONS
    require(sha256(counts) == COUNT_HASH and sha256(labels) == LABEL_HASH, "Unexpected GEO inputs")
    meta = pd.read_csv(labels, sep="\t")
    f = population(meta)
    d = design()
    for k, v in paired(f).items():
        np.testing.assert_array_equal(d[k], v)
    columns = d["columns"]
    wanted = d["names"][columns].tolist()
    x, names, depth, _, _ = extract(counts, meta, f, wanted)
    np.testing.assert_array_equal(depth, d["depth"])
    np.testing.assert_array_equal(wanted, names)
    FOLDER.mkdir(parents=True, exist_ok=True)
    # Unlike the archived-input pipeline, this loader starts from panel counts in pooled order.
    np.save(FOLDER / "counts.npy", x)
    print("Verified public counts, depths, cells and draw indices", flush=True)


@lru_cache(maxsize=1)
def counts():
    return np.load(FOLDER / "counts.npy", mmap_mode="r")


def score(task):
    w, seed, j = task
    d = design()
    rows = samples(w, seed)
    columns = genes(w, "primary", j)
    loc = np.searchsorted(d["columns"], columns)
    np.testing.assert_array_equal(d["columns"][loc], columns)
    x = expression(counts()[np.ix_(rows, loc)], d["depth"][rows])
    y, ix = smooth(pcs(x, 3), "none")
    np.testing.assert_array_equal(ix, np.arange(len(x)))
    h, stats = persistence(y)
    require(y.shape == (1100, 3), "Unexpected primary shape")
    return {
        "window": w,
        "seed": seed,
        "panel": j,
        "pathway": d["terms"][j],
        "ring": stats["ring"],
        "intervals": len(h),
        "diameter": stats["diameter"],
    }


def replay(workers):
    inputs()
    tasks = list(product(WINDOWS, SAMPLES, range(50)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(score, tasks))
    t = pd.DataFrame(rows)
    t.to_csv(FOLDER / "scores.csv", index=False)
    path = OUTPUT / "scores.csv.gz"
    if path.is_file():
        saved = pd.read_csv(path, float_precision="round_trip")
        saved = saved.loc[saved.recipe == "primary"]
    else:
        saved = pd.read_csv(CACHE / "main.csv", float_precision="round_trip").query("recipe=='primary'")
    keys = ["window", "seed", "panel", "pathway"]
    merged = saved.merge(t, on=keys, suffixes=("_stored", "_public"), validate="one_to_one")
    require(len(merged) == len(tasks), "Incomplete public comparison")
    for what in ("intervals", "diameter", "ring"):
        a, b = (merged[what + suffix].to_numpy() for suffix in ("_stored", "_public"))
        print(what, "max difference", np.abs(a - b).max(), flush=True)
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-10)
    print("Verified", len(t), "public fits", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=4)
    replay(cli.parse_args().workers)
