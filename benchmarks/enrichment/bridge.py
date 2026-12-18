"""Hold the 93 genes and cell draws fixed when transferring the synthetic recipe."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..geo_counts import COUNT_HASH, extract
from ..luminal import population
from ..pilot150.geometry import prepare
from ..pilot150.low_memory import diagram
from ..prostate import ANNOTATIONS, COUNTS, LABEL_HASH
from ..statistics import diameter_score
from ..storage import DOWNLOADS, save_npz, sha256
from .androgen import DRAWS, HERE, B
from .coverage import require

FOLDER = HERE / "panel_depth"
RECIPE = "gene_robustnb_normal_110_6"
PERMS = 99


def inputs():
    FOLDER.mkdir(exist_ok=True)
    c, l = DOWNLOADS / COUNTS, DOWNLOADS / ANNOTATIONS
    require(sha256(c) == COUNT_HASH and sha256(l) == LABEL_HASH, "Sources")
    with np.load(HERE / "design.npz") as d, np.load(HERE / "reference.npz") as f:
        names = d["names"].tolist()
        rows = f["rows"]
        ids = f["ids"]
    meta = pd.read_csv(l, sep="\t")
    selected = population(meta).iloc[rows.ravel()].drop_duplicates("sampleID").reset_index(drop=True)
    lookup = pd.Index(selected.sampleID).get_indexer(ids.ravel()).reshape(rows.shape)
    require(lookup.min() >= 0, "Missing cells")
    counts, symbols, depth, _, _ = extract(c, meta, selected, names)
    require(symbols == names, "Gene mismatch")
    np.save(FOLDER / "inputs.npy", counts[lookup], allow_pickle=False)
    print(counts.shape, len(depth), flush=True)


def start():
    global RAW, PANELS
    RAW = np.load(FOLDER / "inputs.npy", mmap_mode="r")
    with np.load(HERE / "panels.npz") as p:
        PANELS = p["panels"]


def run(task):
    ix, j = task
    counts = RAW[j][:, PANELS[max(ix, 0)]].copy(order="C")
    if ix < 0:
        counts = np.random.default_rng([84231, DRAWS[j], 93, -ix]).permuted(counts, axis=0)
    require(counts.sum(1).min() > 0 and counts.sum(0).min() > 0, f"Zero totals for {task}")
    x, dist = prepare(counts, RECIPE)
    require(dist is None and x.shape == (1100, 3) and np.isfinite(x).all(), "Geometry")
    h, d = diagram(x)
    return ix, j, h, d, diameter_score(h[:, 1] - h[:, 0], d), x if ix == 0 else None


def main():
    inputs()
    stats = np.empty((B + 1 + PERMS, 3))
    diam = np.empty_like(stats)
    diagrams = []
    clouds = []
    jobs = [(i, j) for i in [0, *range(-1, -PERMS - 1, -1), *range(1, B + 1)] for j in range(len(DRAWS))]
    with ProcessPoolExecutor(max_workers=5, mp_context=mp.get_context("spawn"), initializer=start) as pool:
        for k, (i, j, h, d, s, x) in enumerate(pool.map(run, jobs, chunksize=3)):
            require((i, j) == jobs[k], "Order changed")
            stats[i, j], diam[i, j] = s, d
            diagrams.append(h.astype(np.float32))
            if i == 0:
                clouds.append(x)
            if k == 299 or k % 600 == 599:
                print("Completed", k + 1, "fits", flush=True)
            if k == 299:
                print(
                    "Panel-based observed",
                    stats[0],
                    "column shuffle tails",
                    ((stats[-PERMS:] >= stats[0]).sum(0) + 1) / 100,
                    flush=True,
                )
    save_npz(
        FOLDER / "results.npz",
        scores=stats,
        diameters=diam,
        clouds=np.stack(clouds),
        jobs=np.array(jobs),
        h1=np.concatenate(diagrams),
        offsets=np.cumsum([0] + list(map(len, diagrams))),
    )
    med = np.median(stats, axis=1)
    print("Target and null medians", med[0], np.median(med[1 : B + 1]))
    print("Random sets as high", int((med[1 : B + 1] >= med[0]).sum()), "of", B)
    print("Within-gene shuffles as high, by draw", (stats[-PERMS:] >= stats[0]).sum(0), "of", PERMS)


if __name__ == "__main__":
    main()
