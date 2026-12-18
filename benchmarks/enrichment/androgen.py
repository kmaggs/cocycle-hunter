"""Single-pathway diagnostic for Hallmark Androgen Response in pooled luminal cells."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import pandas as pd

from ..fitters import principal_components
from ..geo_counts import COUNT_HASH, extract
from ..luminal import paired_draw, population
from ..pilot150.low_memory import diagram
from ..prostate import ANNOTATIONS, COUNTS, LABEL_HASH, gene_symbols
from ..statistics import diameter_score
from ..storage import DOWNLOADS, WORK, save_npz, sha256, write_json
from .coverage import eligible, require

HERE = WORK / "androgen_check"
DRAWS = [49001, 49002, 49003]
B, SEED, BINS = 999, 20261218, 20


def prepare():
    """Fit the gene-wise model once on the complete pooled cohort in bounded memory."""
    HERE.mkdir(exist_ok=True)
    counts, labels = DOWNLOADS / COUNTS, DOWNLOADS / ANNOTATIONS
    require(sha256(counts) == COUNT_HASH and sha256(labels) == LABEL_HASH, "Unexpected source")
    with h5py.File(counts, "r") as h:
        genes = pd.Index(h["matrix/features/name"].asstr()[:])
    unique = sorted(set(genes[~genes.duplicated(keep=False)]))
    meta = pd.read_csv(labels, sep="\t")
    frame = population(meta)
    x, names, depth, detected, receipt = extract(counts, meta, frame, unique)
    require(len(x) == 16813 and detected.min() >= 200, "Cohort changed")
    idx = np.array([paired_draw(frame, seed)[1] for seed in DRAWS])
    require(idx.shape == (3, 1100), "Unexpected draws")
    keep = eligible(x)
    columns = np.flatnonzero(keep)
    names = np.asarray(names)[keep]
    print("Eligible", len(names), "genes", len(frame), "cells", flush=True)
    target = np.flatnonzero(np.isin(names, gene_symbols()[0]))
    require(len(target) == 93, "Androgen panel changed")
    mean = np.empty(len(names))
    freq = np.empty_like(mean)
    phi = np.empty_like(mean)
    y = np.empty((3, 1100, len(names)))
    for start in range(0, len(names), 192):
        sub = slice(start, start + 192)
        z = x[:, columns[sub]].astype(float)
        mean[sub] = z.mean(0)
        freq[sub] = (z > 0).mean(0)
        mu = depth[:, None] * (z.sum(0) / depth.sum())
        phi[sub] = np.maximum(((z - mu) ** 2 - mu).sum(0) / (mu**2).sum(0), 0)
        y[:, :, sub] = ((z - mu) / np.sqrt(mu + phi[sub] * mu**2))[idx]
    require(np.isfinite(y).all(), "Invalid residuals")
    for seed, rows in zip(DRAWS, idx, strict=True):
        archived = WORK / "luminal" / "inputs" / f"prostate_{seed}"
        if archived.with_suffix(".npz").exists():
            with np.load(archived.with_suffix(".truth.npz")) as t, np.load(archived.with_suffix(".npz")) as a:
                np.testing.assert_array_equal(t["ids"], frame.sampleID.to_numpy()[rows])
                np.testing.assert_array_equal(a["depth"], depth[rows])
                order = pd.Index(t["genes"]).get_indexer(names[target])
                require(order.min() >= 0, "Panel not in archive")
                np.testing.assert_array_equal(x[np.ix_(rows, columns[target])], a["S"][:, order])
    np.save(HERE / "residuals.npy", y, allow_pickle=False)
    save_npz(
        HERE / "reference.npz",
        **{k: frame[k].to_numpy()[idx] for k in ("stage", "subtype", "library")},
        ids=frame.sampleID.to_numpy(dtype=str)[idx],
        rows=idx,
    )
    save_npz(HERE / "design.npz", names=names, mean=mean, freq=freq, phi=phi, target=target)
    write_json(
        HERE / "cohort.json",
        {
            "receipt": receipt,
            "eligible": len(names),
            "draws": DRAWS,
            "genes": len(target),
            "raw": COUNT_HASH,
            "annotations": LABEL_HASH,
        },
    )
    print("Ready", y.shape, flush=True)


def bin_ids(field):
    # Equal values always share a stratum.
    bounds = np.quantile(field, np.arange(1, BINS) / BINS)
    return np.searchsorted(bounds, field, side="right")


def match():
    with np.load(HERE / "design.npz") as d:
        mean, freq, genes = (d[i] for i in ("mean", "freq", "target"))
    bins = bin_ids(mean) * BINS + bin_ids(freq)
    strata, take = np.unique(bins[genes], return_counts=True)
    pools = [np.flatnonzero(bins == s) for s in strata]
    rng = np.random.default_rng(SEED)
    random = np.array(
        [
            np.sort(np.concatenate([rng.choice(pool, n, replace=False) for pool, n in zip(pools, take, strict=True)]))
            for _ in range(B)
        ]
    )
    require(np.all(np.diff(random, axis=1) > 0), "Duplicates")
    require(np.all(np.sort(bins[random], axis=1) == np.sort(bins[genes])), "Bad match")
    panels = np.vstack((genes, random))
    save_npz(HERE / "panels.npz", panels=panels, bins=bins, seed=np.array([SEED]))
    print("Number of strata", len(strata), "saturated", sum(len(p) == t for p, t in zip(pools, take, strict=True)))
    for term, z in [
        ("detected", freq),
        ("mean", mean),
        ("log2 average", np.log2(mean)),
        ("androgen overlap", np.isin(np.arange(len(mean)), genes)),
    ]:
        avg = z[panels].mean(1)
        print(term, avg[0], np.quantile(avg[1:], [0.025, 0.5, 0.975]))
    print("Panels", sha256(HERE / "panels.npz"))


def start():
    global RESIDUALS, PANELS
    RESIDUALS = np.load(HERE / "residuals.npy", mmap_mode="r")
    with np.load(HERE / "panels.npz") as f:
        PANELS = f["panels"]


def score(panel_id):
    from ..pilot150.local import move

    result, stats = {}, np.zeros((len(DRAWS), 2))
    for i, draw in enumerate(DRAWS):
        cloud = principal_components(RESIDUALS[i][:, PANELS[panel_id]])
        # The pilot smoother fails explicitly on coincident points.
        # No observed or matched fit in this diagnostic contained one.
        smooth = move(cloud, 110, 6)
        for j, (label, x) in enumerate([("before", cloud), ("after", smooth)]):
            h, d = diagram(x)
            key = f"{draw}_{label}"
            result["h_" + key] = h
            result["diameter_" + key] = np.asarray(d)
            stats[i, j] = diameter_score(h[:, 1] - h[:, 0], d)
            if panel_id == 0:
                result["cloud_" + key] = x
    require(np.isfinite(stats).all(), "Non-finite score")
    save_npz(HERE / "fits" / f"{panel_id:04d}.npz", scores=stats, **result)
    return panel_id, stats


def observed():
    (HERE / "fits").mkdir(exist_ok=True)
    start()
    _, s = score(0)
    print("Target", s, "medians", np.median(s, axis=0), flush=True)


def background(workers):
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=start) as pool:
        for i, _ in pool.map(score, range(1, B + 1), chunksize=2):
            if i % 100 == 0 or i == B:
                print(i, "of", B, flush=True)


def summary():
    scores = []
    for i in range(B + 1):
        with np.load(HERE / "fits" / f"{i:04d}.npz") as f:
            scores.append(f["scores"])
    all_scores = np.asarray(scores)
    med = np.median(all_scores, axis=1)
    count = np.sum(med[1:] >= med[0], axis=0)
    stats = {
        "B": B,
        "seed": SEED,
        "draws": DRAWS,
        "methods": ["before", "after"],
        "observed": all_scores[0].tolist(),
        "medians": med[0].tolist(),
        "null_median": np.median(med[1:], axis=0).tolist(),
        "null_95th": np.quantile(med[1:], 0.95, axis=0).tolist(),
        "at_least": count.tolist(),
        "p": ((1 + count) / (1 + B)).tolist(),
    }
    print(json.dumps(stats, indent=2))
    write_json(HERE / "results.json", stats)
    save_npz(HERE / "scores.npz", scores=all_scores, medians=med)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "match", "observed", "background", "summary", "all"])
    parser.add_argument("--workers", type=int, default=5)
    a = parser.parse_args()
    for func in (prepare, match, observed, background, summary):
        if a.step in (func.__name__, "all"):
            if func == background:
                func(a.workers)
            else:
                func()


if __name__ == "__main__":
    main()
