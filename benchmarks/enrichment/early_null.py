"""Matched gene-label permutations within early-regeneration HVGs only."""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy.spatial.distance import pdist, squareform

from ..fitters import principal_components
from ..pilot150.low_memory import intervals
from ..statistics import diameter_score
from ..storage import save_npz, sha256
from .androgen import HERE
from .cell_cycle import WINDOW
from .coverage import require
from .early_hvg import OUT as SOURCE
from .early_hvg import RAW, SIZES
from .ties import move

OUT = SOURCE / "matched"
CACHE = HERE / "early_hvg" / "matched"
B = 99
SEED = (20261218, 6065)
BINS = 20
N = 6065
STATES = ("before", "after")


def bins(values):
    return np.searchsorted(np.quantile(values, np.arange(1, BINS) / BINS), values, side="right")


def randomize(strata, targets):
    pools = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    rng = np.random.default_rng(SEED)
    out = {k: np.empty((B + 1, len(v)), np.int32) for k, v in targets.items()}
    for k, t in targets.items():
        out[k][0] = np.sort(t)
    for i in range(1, B + 1):
        labels = np.arange(len(strata))
        for group in pools:
            labels[group] = rng.permutation(group)
        for k, t in targets.items():
            out[k][i] = np.sort(labels[t])
    for k, arr in out.items():
        require(np.all(np.diff(arr, axis=1) > 0), "Duplicate gene")
        require(np.all(np.sort(strata[arr], axis=1) == np.sort(strata[arr[0]])), "Bad match")
        used, cnt = np.unique(strata[arr[0]], return_counts=True)
        capacities = np.array([(strata == s).sum() for s in used])
        print(
            k, "strata", len(used), "saturated", np.sum(cnt == capacities), "fixed genes", cnt[cnt == capacities].sum()
        )
    for short, big in [("Small", "Medium"), ("Medium", "Large")]:
        require(all(np.isin(a, b).all() for a, b in zip(out[short], out[big], strict=True)), "Lost nesting")
    return out


def prepare(raw):
    import anndata as ad
    import scanpy as sc

    require(sha256(raw) == RAW, "Wrong source")
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    with h5py.File(raw) as h:
        obs = read_elem(h["obs"])
        names = read_elem(h["var"]).index
        stage = obs.timepoint.str.slice(1, 3).astype(int)
        early = stage.isin(WINDOW)
        # Slice CSR rows directly. No expression from other stages enters the experiment.
        layer = h["layers/log1p_10k"]
        from anndata.io import sparse_dataset

        x = sparse_dataset(layer)[np.flatnonzero(early.to_numpy()), :]
        require(x.shape == (N, 19287), "Unexpected early rows")
    with np.load(SOURCE / "geometry.npz") as a:
        np.testing.assert_array_equal(a["stage"], stage[early].to_numpy())
        np.testing.assert_array_equal(a["library"], obs.loc[early, "batchID"].astype(str).str[-1].astype(int))
        panels = {k: a[k + "_genes"] for k in SIZES}
    flags = sc.pp.highly_variable_genes(ad.AnnData(x, var=pd.DataFrame(index=names)), flavor="seurat", inplace=False)
    universe = names[flags.highly_variable].sort_values()
    require(len(universe) == 2496 and universe.is_unique, "Changed background")
    genes = universe.to_numpy(dtype=str)
    data = x[:, names.get_indexer(universe)].toarray()
    np.save(CACHE / "log.npy", data, allow_pickle=False)
    mean = data.mean(0, dtype=float)
    detection = np.count_nonzero(data, axis=0) / N
    strata = bins(mean) * BINS + bins(detection)
    targets = {k: universe.get_indexer(v) for k, v in panels.items()}
    require(all(t.min() >= 0 for t in targets.values()), "Target not in early HVGs")
    draws = randomize(strata, targets)
    save_npz(
        OUT / "draws.npz", genes=genes, mean=mean, detection=detection, strata=strata, seed=np.array(SEED), **draws
    )
    for k, sets in draws.items():
        for label, y in (("mean", mean), ("detected", detection), ("overlap", np.isin(np.arange(len(genes)), sets[0]))):
            f = y[sets].mean(1)
            print(k, label, round(f[0], 5), np.quantile(f[1:], [0.025, 0.5, 0.975]))
    print("Design frozen", sha256(OUT / "draws.npz"), flush=True)


def start():
    global MATRIX, SETS, DESIGN
    MATRIX = np.load(CACHE / "log.npy", mmap_mode="r")
    with np.load(OUT / "draws.npz") as a:
        SETS = {k: a[k] for k in SIZES}
    DESIGN = sha256(OUT / "draws.npz")


def fit(task):
    k, i = task
    file = CACHE / f"{k}_{i:03d}.npz"
    if file.exists():
        with np.load(file) as z:
            require(z["design"].item() == DESIGN, "Stale run")
            np.testing.assert_array_equal(z["cols"], SETS[k][i])
            return k, i, float(z["after_score"]), 0.0
    t = time.monotonic()
    cols = SETS[k][i]
    x = np.ascontiguousarray(MATRIX[:, cols], dtype=float)
    pcs = principal_components(x)
    results = {"design": np.array(DESIGN), "cols": cols}
    for state in STATES:
        y = pcs if state == "before" else move(pcs, N // 10, 6)
        d = pdist(y)
        h, _ = intervals(squareform(d.astype(np.float32)), max_cells=N)
        diameter = float(d.max())
        del d
        score = diameter_score(h[:, 1] - h[:, 0], diameter)
        results[state] = y
        results[state + "_h"] = h
        results[state + "_diameter"] = np.array(diameter)
        results[state + "_score"] = np.array(score)
        if i == 0:
            key = f"{k}_full_{state}"
            with np.load(SOURCE / "geometry.npz") as a:
                np.testing.assert_array_equal(y, a[key])
                np.testing.assert_array_equal(h, a[key + "_h"])
    save_npz(file, **results)
    return k, i, score, time.monotonic() - t


def run(workers):
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=start) as pool:
        for part in [range(1), range(1, B + 1)]:
            jobs = [pool.submit(fit, (k, i)) for i in part for k in SIZES]
            for f in as_completed(jobs):
                k, i, score, t = f.result()
                print(time.strftime("%H%M%S"), k, i, round(score, 6), round(t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.prepare:
        prepare(a.prepare)
    else:
        run(a.workers)
