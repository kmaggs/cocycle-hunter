"""Run the predeclared 50-Hallmark ranking and its paired sensitivities."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd

from ...storage import save_npz, sha256
from ..coverage import require
from .core import CACHE, ROOT, SAMPLES, WINDOWS, central_mask, pcs, persistence, smooth
from .prepare import CELLS

# expression layer, feature mask, maximum PCs, density rule
RECIPES = {
    "primary": ("single", "single", 3, "none"),
    "pc2": ("single", "single", 2, "none"),
    "pc5": ("single", "single", 5, "none"),
    "post02": ("single", "single", 3, "post02"),
    "renorm": ("renorm", "single", 3, "none"),
    "second": ("two", "single", 3, "none"),
    "second_hvg": ("two", "two", 3, "none"),
    "cross": ("single", "cross", 3, "none"),
    "detected": ("single", "detect", 3, "none"),
    "full": ("single", "single", 3, "none"),
    "full_second": ("two", "two", 3, "none"),
}
GROUPS = {
    "main": ("primary", "pc2", "pc5", "post02"),
    "other": ("renorm", "second", "second_hvg", "cross", "detected"),
    "full": ("full", "full_second"),
}
FITS = CACHE / "fits"
OUTPUT = ROOT / "screen"


@lru_cache(maxsize=1)
def design():
    with np.load(CELLS) as f:
        return dict(f)


@lru_cache(maxsize=2)
def matrix(layer):
    return np.load(CACHE / f"{layer}.npy", mmap_mode="r")


def genes(window, recipe, pathway):
    d = design()
    key = RECIPES[recipe][1]
    if key == "cross":
        key, window = "single", WINDOWS[1 - WINDOWS.index(window)]
    return np.flatnonzero(d["available"][pathway] & d[f"{key}_{window}"])


def samples(window, seed):
    d = design()
    if seed == 0:
        require(window == "early", "Full fit uses the early population only")
        return d["early_rows"]
    return d[window][SAMPLES.index(seed)]


def read(layer, cols, rows):
    d = design()
    i = np.searchsorted(d["columns"], cols)
    np.testing.assert_array_equal(d["columns"][i], cols)
    x = matrix("single" if layer == "renorm" else layer)[np.ix_(i, rows)].T.astype(float, order="C")
    if layer == "renorm":
        x *= d["scale"][rows, None]
    return x


def location(window, seed, recipe, pathway):
    return FITS / recipe / f"{window}_{seed}_{pathway:02}.npz"


def jobs(group):
    windows = WINDOWS if group != "full" else ("early",)
    seeds = SAMPLES if group != "full" else (0,)
    return [
        (w, s, p, GROUPS[group] if group == "main" else (r,))
        for w, s, p, r in product(windows, seeds, range(50), GROUPS[group][:1] if group == "main" else GROUPS[group])
    ]


def check_inputs():
    origin = json.loads((ROOT / "inputs.json").read_text())
    choice = json.loads((ROOT / "pilot" / "choice.json").read_text())
    require(sha256(CELLS) == origin["design"], "Changed inputs")
    require((choice["pcs"], choice["trim"]) == RECIPES["primary"][2:], "Wrong primary rule")
    require(choice["draw_table"] == sha256(ROOT / "pilot" / "develop.csv"), "Changed development draws")
    for file in ("single.npy", "two.npy"):
        require(sha256(CACHE / file) == origin["expression"][file], "Rebuild expression cache")
    d = design()
    np.testing.assert_array_equal(d["seeds"], SAMPLES)
    require(len(set(d["terms"])) == 50, "Duplicate pathways")
    return fingerprint()


@lru_cache(maxsize=1)
def fingerprint():
    files = [ROOT / name for name in ("core.py", "screen.py", "inputs.json", "pilot/choice.json")]
    files += [ROOT.parent / "ties.py", ROOT.parents[1] / "statistics.py", ROOT.parents[1] / "fitters.py"]
    files += [ROOT.parents[1] / "pilot150" / file for file in ("low_memory.py", "lune.cpp")]
    return hashlib.sha256("".join(map(sha256, files)).encode()).hexdigest()


def one(job):
    window, seed, panel, recipes = job
    d = design()
    rows = samples(window, seed)
    fits = []
    first = recipes[0]
    layer, membership = RECIPES[first][:2]
    cols = genes(window, first, panel)
    pc, untrimmed = None, {}
    for recipe in recipes:
        require(RECIPES[recipe][:2] == (layer, membership), "Cannot share basis")
        target = location(window, seed, recipe, panel)
        if target.exists():
            with np.load(target) as old:
                require(old["fingerprint"].item() == fingerprint(), "Run source changed. Use a fresh fit cache.")
                memo = json.loads(str(old["row"].item()))
                require(
                    (memo["window"], memo["seed"], memo["panel"], memo["recipe"]) == (window, seed, panel, recipe),
                    "Wrong cache key",
                )
                fits.append(memo)
                continue
        if pc is None:
            pc = pcs(read(layer, cols, rows)) if len(cols) >= 2 else np.empty((len(rows), 0))
        _, _, requested, trim = RECIPES[recipe]
        base = pc[:, :requested].copy()
        dims = base.shape[1]
        row = {
            "window": window,
            "seed": seed,
            "panel": panel,
            "pathway": str(d["terms"][panel]),
            "recipe": recipe,
            "layer": layer,
            "membership": membership,
            "genes": len(cols),
            "cells": len(rows),
            "requested": requested,
            "pcs": dims,
            "trim": trim,
            "neighbors": len(rows) // 10,
        }
        if dims < 2:
            row.update(status="insufficient_rank")
            x, ix, h = base, np.arange(len(base)), np.empty((0, 2))
        else:
            if dims not in untrimmed:
                untrimmed[dims] = smooth(base, "none")[0]
            raw = untrimmed[dims]
            x, ix = smooth(base, trim, raw)
            center = central_mask(raw)
            h, stats = persistence(x)
            row.update(
                status="ok" if dims == requested else "reduced_rank",
                **stats,
                central=int(center.sum()),
                central_removed=int(center.sum() - center[ix].sum()),
            )
        arrays = {
            "pc": base,
            "x": x,
            "ids": ix,
            "h": h.astype(np.float32),
            "cols": cols,
            "rows": rows,
            "fingerprint": fingerprint(),
            "row": json.dumps(row, sort_keys=True),
        }
        np.testing.assert_array_equal(h, arrays["h"])
        save_npz(target, **arrays)
        fits.append(row)
    return fits


def run(group, workers):
    start = time.monotonic()
    digest = check_inputs()
    tasks = jobs(group)
    print(group, len(tasks), "jobs", digest, flush=True)
    records = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, fits in enumerate(pool.map(one, tasks), start=1):
            records.extend(fits)
            if i == 1 or i % (5 if group == "full" else 100) == 0:
                print(i, "of", len(tasks), round(time.monotonic() - start, 1), "s", flush=True)
    df = pd.DataFrame(records)
    n = 50 * len(GROUPS[group]) * (1 if group == "full" else 20)
    require(len(df) == n and not df.duplicated(["window", "seed", "pathway", "recipe"]).any(), "Incomplete")
    df.sort_index(axis=1).to_csv(CACHE / (group + ".csv"), index=False)
    print("Complete", group, df.status.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=list(GROUPS))
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    run(args.group, args.workers)
