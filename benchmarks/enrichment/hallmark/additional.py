"""Prepare pilot archives and direct before-versus-after comparisons for the report."""

import json
from itertools import product

import numpy as np
import pandas as pd

from ...statistics import diameter_score
from ...storage import save_npz, sha256, write_json
from ..coverage import require
from .core import DIMS, FILTERS, ROOT, SAMPLES, WINDOWS, persistence
from .export import rankings
from .pilot import ARCHIVE, CHECK, DEST, DEVELOP, FOLDER
from .screen import OUTPUT, RECIPES, design, genes

DIAG = ROOT / "diagnostics"


def archive_pilot():
    """Losslessly retain actual diagrams, index masks, known phases and first-draw geometry."""
    keep = {}
    receipts = {}
    for seed in (*DEVELOP, *CHECK):
        p = ARCHIVE / f"{seed}.npz"
        receipts[str(seed)] = json.loads(p.with_suffix(".json").read_text())
        require(receipts[str(seed)]["sha256"] == sha256(p), "Changed simulation")
    write_json(DEST / "simulations.json", receipts)
    for level in ["develop", "check", "transfer"]:
        block = {}
        t = pd.read_csv(DEST / (level + ".csv"), float_precision="round_trip")
        for (name, seed), table in t.groupby(["case", "seed"]):
            prefix = f"{name}_{seed}_"
            with np.load(FOLDER / f"{name}_{seed}.npz") as a:
                if "truth" in a:
                    block[prefix + "truth"] = a["truth"]
                block[prefix + "interior"] = a["interior"]
                save = seed in [DEVELOP[0], CHECK[0], SAMPLES[0]]
                if save:
                    keep[prefix + "pc"] = a["pc"]
                for d, trim in product(DIMS, FILTERS):
                    k = f"d{d}_{trim}_"
                    row = table[(table.pcs == d) & (table.trim == trim)].iloc[0]
                    x, ids, h = a[k + "x"], a[k + "ids"], a[k + "h"]
                    require(row.retained == len(x) == len(ids) and row.intervals == len(h), "Wrong pilot geometry")
                    life = np.diff(h.astype(float), axis=1).ravel()
                    np.testing.assert_allclose(diameter_score(life, row.diameter), row.ring, rtol=1e-12)
                    block[prefix + k + "h"] = h
                    block[prefix + k + "drop"] = np.setdiff1d(np.arange(row.cells), ids).astype(np.uint16)
                    for what in ("phase", "trace"):
                        if k + what in a:
                            block[prefix + k + what] = a[k + what]
                    if save and not trim.startswith("post"):
                        keep[prefix + k + "x"] = x
        save_npz(DEST / (level + "-fits.npz"), **block)
        print(level, len(t), "pilot scores checked", flush=True)
    save_npz(DEST / "examples.npz", **keep)


def annotate():
    DIAG.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(OUTPUT / "scores.csv.gz", float_precision="round_trip")
    main = t[t.recipe == "primary"]
    raw = pd.concat(
        [pd.read_csv(OUTPUT / f"unsmoothed-{w}.csv", float_precision="round_trip").assign(window=w) for w in WINDOWS]
    )
    keys = ["window", "seed", "panel", "pathway"]
    raw = raw.merge(main[keys + ["genes", "cells", "requested", "pcs"]], on=keys, validate="one_to_one")
    raw = raw.assign(recipe="unsmoothed")
    before, summary = rankings(raw)
    before.to_csv(DIAG / "before-draws.csv", index=False)
    summary.to_csv(DIAG / "before.csv", index=False)
    d = design()
    rows = []
    for w, recipe in product(WINDOWS, RECIPES):
        if recipe.startswith("full") and w != "early":
            continue
        for j, name in enumerate(d["terms"]):
            cols = genes(w, recipe, j)
            other = genes(WINDOWS[1 - WINDOWS.index(w)], recipe, j)
            rows.append(
                {
                    "window": w,
                    "recipe": recipe,
                    "pathway": name,
                    "panel": j,
                    "n": len(cols),
                    "shared_with_other_window": len(np.intersect1d(cols, other))
                    if not recipe.startswith("full")
                    else np.nan,
                    "mouse_symbols": " ".join(d["names"][cols]),
                }
            )
    pd.DataFrame(rows).to_csv(DIAG / "genes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    # Save first-draw pre-smoothing diagrams for secondary point-cloud comparisons.
    arrays = {}
    rows = []
    for group, w in product(["main", "other"], WINDOWS):
        with np.load(OUTPUT / f"{group}-{w}-geometry.npz") as a:
            for k in a.files:
                if not k.endswith("_pc") or k.startswith("primary_"):
                    continue
                base = a[k]
                r, seed, j = k[:-3].rsplit("_", 2)
                h, stats = persistence(base)
                arrays[w + "_" + k[:-3] + "_raw_h"] = h.astype(np.float32)
                rows.append({"window": w, "recipe": r, "seed": seed, "panel": j, **stats})
    save_npz(DIAG / "first-draw-raw.npz", **arrays)
    pd.DataFrame(rows).to_csv(DIAG / "first-draw-raw.csv", index=False)


if __name__ == "__main__":
    archive_pilot()
    annotate()
