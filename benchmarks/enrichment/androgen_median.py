"""Re-score the frozen 93-gene all-stage local PCA fits by exact median pair distance."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

from ..statistics import diameter_score
from ..storage import sha256
from .androgen import DRAWS
from .androgen_grid import ARCHIVED, file_for
from .androgen_single import DESIGN, SINGLE
from .androgen_stages import SIZES, B
from .coverage import require

OUT = ARCHIVED.out.parent / "median-distance"
INPUTS = {"single": SINGLE, "two_step": ARCHIVED}
KEY = ["input", "cells", "control"]
COLS = ["original", "robust"]


def measure(job):
    label, n, i, d, source, cols = job
    study = INPUTS[label]
    path = file_for(93, d, n, study.pipes["local"][0], i, study)
    with np.load(path) as f:
        require(f["source"].item() == source, "Stale fit")
        np.testing.assert_array_equal(f["cols"], cols)
        x, h = f["after"], f["after_h"]
        require(x.shape == (n, 3) and np.isfinite(x).all(), "Wrong cloud")
        distances = pdist(x)
        diameter = distances.max()
        life = h[:, 1] - h[:, 0]
        original = diameter_score(life, diameter)
        require(diameter == f["after_diameter"].item() and original == f["after_ring"].item(), "Score drift")
        median = np.median(distances, overwrite_input=True)
        robust = diameter_score(life, np.sqrt(2) * median)
        return (label, n, i, d, diameter, median, original, robust)


def calculate(workers):
    sources = {s: sha256(study.out / "inputs.json") for s, study in INPUTS.items()}
    for study in INPUTS.values():
        require(json.loads((study.out / "inputs.json").read_text())["design"] == sha256(DESIGN), "Design drift")
    with np.load(DESIGN) as g:
        panels = g["genes93"]
        np.testing.assert_array_equal(g["draws"], DRAWS)
        for n in SIZES:
            for stage in g["stage"][:, :n]:
                np.testing.assert_array_equal(np.bincount(stage), np.full(11, n // 11))
    records = []
    with ProcessPoolExecutor(workers) as pool:
        for n in SIZES:
            jobs = [(s, n, i, d, sources[s], panels[i]) for i, d, s in product(range(B + 1), DRAWS, INPUTS)]
            rows = list(pool.map(measure, jobs, chunksize=2))
            records.extend(rows)
            print("Verified and rescored", n, len(rows), flush=True)
    scores = pd.DataFrame(records, columns=[*KEY, "draw", "diameter", "pair_median", *COLS])
    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT / "scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


def summarize():
    x = pd.read_csv(OUT / "scores.csv.gz", float_precision="round_trip")
    expected = set(product(INPUTS, SIZES, range(B + 1), DRAWS))
    require(
        len(x) == len(expected) and set(x[[*KEY, "draw"]].itertuples(index=False, name=None)) == expected, "Missing fit"
    )
    np.testing.assert_allclose(x.robust, x.original * x.diameter / (np.sqrt(2) * x.pair_median), rtol=1e-12, atol=0)
    medians = x.groupby(KEY, sort=True)[COLS].median()
    rows = []
    for label, study in INPUTS.items():
        old = pd.read_csv(study.out / "scores.csv.gz", float_precision="round_trip")
        old = old[(old.genes == 93) & (old.pipeline == "local")].set_index(["cells", "control", "draw"]).sort_index()
        current = x[x.input == label].set_index(["cells", "control", "draw"]).sort_index()
        np.testing.assert_array_equal(current.index.to_list(), old.index.to_list())
        np.testing.assert_array_equal(current.original, old.ring)
        np.testing.assert_array_equal(current.diameter, old.diameter)
        ref = (
            pd.read_csv(study.out / "summary.csv", float_precision="round_trip")
            .query("genes==93 and pipeline=='local'")
            .set_index("cells")
        )
        for n in SIZES:
            group = medians.loc[label, n]
            row = {"input": label, "cells": n}
            for col in COLS:
                target = group.at[0, col]
                controls = group.loc[1:, col]
                hits = int((controls >= target).sum())
                row.update(
                    {
                        col: target,
                        col + "_control": controls.median(),
                        col + "_ge": hits,
                        col + "_p": (1 + hits) / (1 + B),
                    }
                )
            np.testing.assert_array_equal(
                [row["original"], row["original_ge"], row["original_p"]],
                ref.loc[n, ["ring", "null_ge", "p_nominal"]].to_numpy(),
            )
            rows.append(row)
    medians.to_csv(OUT / "medians.csv")
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=5)
    cli.add_argument("--summary-only", action="store_true")
    args = cli.parse_args()
    if not args.summary_only:
        calculate(args.workers)
    summarize()
