"""Interpret the selected loops without changing the blind rankings."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd

from ...embedding import arc90
from ...storage import save_npz
from ..androgen_readout import chronology
from ..coverage import require
from .core import REFS, SAMPLES, phase_fit
from .screen import GROUPS, OUTPUT, check_inputs, design, genes, location, read

# Use the chosen target sets, never a best-per-sample choice.
OUT = OUTPUT / "biology"


def within_library(phi, library, values):
    """R-squared of one circular harmonic after removing library-specific means."""
    angle = 2 * np.pi * phi
    z = np.column_stack((np.cos(angle), np.sin(angle), values))
    for b in np.unique(library):
        z[library == b] -= z[library == b].mean(0)
    a, y = z[:, :2], z[:, 2:]
    beta = np.linalg.lstsq(a, y, rcond=None)[0]
    denom = np.sum(y**2, axis=0)
    if not np.all(denom > 0) or np.linalg.matrix_rank(a) < 2:
        return np.full(y.shape[1], np.nan)
    return 1 - np.sum((y - a @ beta) ** 2, axis=0) / denom


def markers(w):
    d = design()
    excluded = d["available"].any(0) & d["single_" + w]
    return [np.flatnonzero(d[key] & ~excluded) for key in ["s", "g2m"]]


def record(recipe, seed, name, *, marker_lists=None):
    w = "all" if name == REFS[0] else "early"
    d = design()
    p = list(d["terms"]).index(name)
    with np.load(location(w, seed, recipe, p)) as f:
        x, h = f["x"], f["h"].astype(float)
        rows = f["rows"][f["ids"]]
        cfg = json.loads(f["row"].item())
        np.testing.assert_array_equal(genes(w, recipe, p), f["cols"])
    fit, status = phase_fit(x, h)
    basic = {"window": w, "recipe": recipe, "seed": seed, "pathway": name}
    row = {
        **basic,
        "genes": cfg["genes"],
        "ring": cfg["ring"],
        "status": status,
        "cells": cfg["cells"],
        "retained": len(x),
    }
    if fit is None:
        return row, [], {}
    stage, library = d["stage"][rows], d["library"][rows]
    support, phase, trace = fit["support"], fit["phase"], fit["trace"]
    row.update(
        supported=int(support.sum()),
        coverage=float(support.sum() / cfg["cells"]),
        arc90_deg=arc90(phase[support] * 2 * np.pi),
        trace_n=len(trace),
        trace_stages=len(np.unique(stage[trace])),
        active=fit["active"],
    )
    arrays = {"rows": rows, **fit}
    time_rows = []
    if w == "all":
        row["trace_early"] = np.isin(stage[trace], [4, 5, 6, 7, 8]).mean()
        for scale in ("native", "rank"):
            try:
                values, by_stage = chronology(phase, stage, library, scale)
            except ValueError as e:
                if str(e) not in {"Missing stage for chronology", "Undefined stage direction"}:
                    raise
                row["chronology_status"] = str(e)
            else:
                row.update(values, chronology_status="ok")
                time_rows += [{**basic, **r} for r in by_stage]
    else:
        heldout = markers(w) if marker_lists is None else marker_lists
        for cols in heldout:
            require(len(cols) > 0 and not np.intersect1d(cols, genes(w, recipe, p)).size, "Marker leakage")
        signals = np.column_stack([read("single", cols, rows).mean(1) for cols in heldout])
        lib = 2 * stage + library
        values = within_library(phase[support], lib[support], signals[support])
        row.update(s_r2=values[0], g2m_r2=values[1], markers_r2=values.mean())
        arrays["signals"] = signals
    prefix = f"{recipe}_{seed}_{p:02}_"
    return row, time_rows, {prefix + k: v for k, v in arrays.items()}


def run(group):
    check_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    if group == "main":
        tasks = list(product(GROUPS["main"], SAMPLES, REFS))
    else:
        tasks = list(product(GROUPS["other"], SAMPLES, [REFS[0]]))
    rows, times, coords = [], [], {}
    for i, key in enumerate(tasks, 1):
        row, stages, arrays = record(*key)
        rows.append(row)
        times += stages
        coords.update(arrays)
        if i % 10 == 0:
            print(i, "of", len(tasks), flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(OUT / f"{group}.csv", index=False)
    pd.DataFrame(times).to_csv(OUT / f"{group}-stages.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    save_npz(OUT / f"{group}.npz", **coords)
    print(data.status.value_counts().to_dict(), flush=True)
    print(
        data.groupby(["recipe", "pathway"])[
            ["ring", "coverage", "arc90_deg", "native", "rank"] + (["s_r2", "g2m_r2"] if group == "main" else [])
        ]
        .median()
        .round(3)
        .to_string(),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=["main", "other"])
    args = cli.parse_args()
    run(args.group)
