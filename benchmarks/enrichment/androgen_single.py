"""One log of whole-transcriptome UMIs for the frozen all-stage androgen pilot."""

import argparse
import gc
import json
from itertools import product

import numpy as np
import pandas as pd

from ..fitters import expression
from ..geo_counts import COUNT_HASH, extract
from ..luminal import population
from ..prostate import ANNOTATIONS, COUNTS, LABEL_HASH
from ..storage import DOWNLOADS, save_npz, sha256, write_json
from .androgen import DRAWS, HERE
from .androgen_grid import Study, run
from .androgen_stages import OUT as PREVIOUS
from .androgen_stages import PANELS, SIZES, nested
from .coverage import require

OUT = PREVIOUS.parent / "single-log"
CACHE = HERE / "single_log"
DESIGN = PREVIOUS / "design.npz"
PIPES = {"log": ("single", "before"), "local": ("single", "after")}
SINGLE = Study(OUT, CACHE, PIPES)


def prepare():
    """Rebuild from GEO, reusing the frozen sample indices and gene lists."""
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    counts, annot = DOWNLOADS / COUNTS, DOWNLOADS / ANNOTATIONS
    require(sha256(counts) == COUNT_HASH and sha256(annot) == LABEL_HASH, "Source changed")
    meta = pd.read_csv(annot, sep="\t")
    cells = population(meta)
    rows = np.stack([nested(cells, seed) for seed in DRAWS])
    digest = sha256(DESIGN)
    require(digest == json.loads((PREVIOUS / "inputs.json").read_text())["design"], "Altered prior design")
    with np.load(DESIGN) as d:
        np.testing.assert_array_equal(rows, d["rows"])
        for what in ("stage", "library", "subtype"):
            np.testing.assert_array_equal(cells[what].to_numpy()[rows], d[what])
        unique, reverse = np.unique(rows, return_inverse=True)
        np.testing.assert_array_equal(reverse.reshape(rows.shape), d["pos"])
        genes = d["genes"]
        detection = d["detection"]
    print("Verified all nested samples. Reading raw counts.", flush=True)
    x, names, depth, detected, receipt = extract(counts, meta, cells, genes.tolist())
    np.testing.assert_array_equal(names, genes)
    require(x.shape == (16813, 12982) and receipt["genes"] == 27998 and detected.min() >= 200, "Changed cohort")
    np.testing.assert_allclose((x > 0).mean(0), detection, atol=1e-12, rtol=0)
    # Keep the original UMI depth across all genes, including those outside the eligible background.
    path = CACHE / "single.npy"
    a = np.lib.format.open_memmap(path, mode="w+", shape=(len(genes), len(unique)), dtype=float)
    mean = np.empty(len(genes))
    for start in range(0, len(genes), 128):
        cols = slice(start, start + 128)
        block = expression(x[:, cols], depth)
        mean[cols] = block.mean(0, dtype=float)
        a[cols] = block[unique].T
    a.flush()
    with np.load(DESIGN) as d:
        for p in PANELS:
            columns = d[f"genes{p}"][0]
            direct = np.log2(1 + 10000.0 * x[np.ix_(unique, columns)] / depth[unique, None]) * np.log(2)
            np.testing.assert_allclose(a[columns].T, direct, rtol=1e-12, atol=1e-12)
    save_npz(OUT / "abundance.npz", mean=mean, depth=depth[rows])
    write_json(
        OUT / "inputs.json",
        {
            "design": digest,
            "raw": COUNT_HASH,
            "labels": LABEL_HASH,
            "extraction": receipt,
            "single_hash": sha256(path),
            "abundance_hash": sha256(OUT / "abundance.npz"),
            "expression": "ln(1 + 10000 * count / total_cell_umis)",
            "eligible_genes": len(names),
            "unique_cells": len(unique),
            "draws": DRAWS,
            "sizes": SIZES,
            "control_matching": "Fixed lists from the archived two-step layer. No re-matching.",
        },
    )
    print("Ready", receipt, flush=True)


def phases():
    from .androgen_phase import one

    for pipe, n, p, d in product(("local", "log"), SIZES, reversed(PANELS), DRAWS):
        one(p, d, n, pipe, SINGLE)
        gc.collect()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["prepare", "grid", "phases", "readout", "summary"])
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "phases":
        phases()
    elif args.step == "readout":
        from .androgen_readout import collect

        table = collect(study=SINGLE)
        print(
            table.groupby(["genes", "cells", "pipeline"])[["ring", "native", "rank", "arc90_deg", "trace_early"]]
            .median()
            .round(3)
            .to_string()
        )
    elif args.step == "summary":
        from .androgen_summary import export

        meta = json.loads((OUT / "inputs.json").read_text())
        require(sha256(OUT / "abundance.npz") == meta["abundance_hash"], "Unexpected abundance data")
        with np.load(OUT / "abundance.npz") as z:
            export(SINGLE, z["mean"])
    else:
        run(args.workers, study=SINGLE)
