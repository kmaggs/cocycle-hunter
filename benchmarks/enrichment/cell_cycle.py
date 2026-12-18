"""Inspect cell-cycle geometry on the same samples as the early androgen check."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ..fibroblasts import MARKERS
from ..fitters import principal_components
from ..pilot150.low_memory import diagram
from ..statistics import diameter_score
from ..storage import save_npz, sha256
from .androgen import DRAWS, HERE
from .coverage import GMT, ORTHOLOGS, require
from .ties import move

LEGACY = "feac8dd648da4efcc02ecdd3c0cfeef58637a229cb1d524aec47c48c07aaa971"
PANELS = {"original": "Original markers", "e2f": "E2F Targets", "g2m": "G2-M Checkpoint", "spindle": "Mitotic Spindle"}
OUT = Path(__file__).parent / "cell-cycle"
WINDOW = (4, 5, 6, 7, 8)


def genes(a, names):
    for f, d in [
        (a.legacy, LEGACY),
        (a.gmt, GMT),
        (a.orthologs, ORTHOLOGS),
        (MARKERS, "eb666ba4f7b7a8b2845e1586d42687feaf813e9fa1fdadba89dacd4093411ac0"),
    ]:
        require(sha256(f) == d, "Changed source")
    with h5py.File(a.legacy) as h:
        original = set(h["var/_index"].asstr()[:])
    mapping = np.load(a.orthologs, allow_pickle=True).item()

    def index(symbols):
        return np.flatnonzero(np.isin(names, [mapping[g] for g in symbols if isinstance(mapping.get(g), str)]))

    sets = {r[0]: r[2:] for r in (line.split("\t") for line in a.gmt.read_text().splitlines())}
    keys = {
        key: (np.flatnonzero(np.isin(names, list(original))) if key == "original" else index(sets[label]))
        for key, label in PANELS.items()
    }
    require([len(k) for k in keys.values()] == [25, 187, 181, 188], "Changed panel")
    cc = MARKERS.read_text().split()
    return keys, index(cc[:43]), index(cc[43:])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("gmt", "orthologs", "legacy"):
        cli.add_argument("--" + key, type=Path, required=True)
    a = cli.parse_args()
    OUT.mkdir(exist_ok=True)
    with np.load(HERE / "design.npz") as d:
        names = d["names"]
    with np.load(HERE / "reference.npz") as r:
        stage, lib, subtype = r["stage"], r["library"], r["subtype"]
    z = np.load(HERE / "residuals.npy", mmap_mode="r")
    panels, s, g = genes(a, names)
    out = {"stage": stage, "library": lib, "subtype": subtype}
    records = []
    for label, members in panels.items():
        refs = [np.setdiff1d(m, members) for m in (s, g)]
        require(not np.intersect1d(*refs).size and all(len(m) > 0 for m in refs), "Marker overlap")
        out[label + "_genes"] = names[members]
        for m, ix in zip(("s", "g2m"), refs, strict=True):
            out[f"{label}_{m}_genes"] = names[ix]
            out[f"{label}_{m}"] = z[:, :, ix].mean(2)
        for j, draw in enumerate(DRAWS):
            for window, rows in [
                ("all", np.arange(1100)),
                ("early", np.flatnonzero(np.isin(stage[j], WINDOW))),
                ("archive", np.flatnonzero(np.isin(stage[j], WINDOW[:-1]))),
            ]:
                n = len(rows)
                require(n == {"all": 1100, "archive": 400, "early": 500}[window], "Window changed")
                key = f"{label}_{draw}_{window}"
                out[key + "_rows"] = rows
                x = principal_components(z[j][np.ix_(rows, members)])
                smooth = move(x, n // 10, 6)
                for state, pts in [("before", x), ("after", smooth)]:
                    h, d = diagram(pts)
                    life = h[:, 1] - h[:, 0]
                    ring = diameter_score(life, d)
                    out[f"{key}_{state}"] = pts
                    out[f"{key}_{state}_h"] = h
                    records.append(
                        {
                            "panel": label,
                            "draw": draw,
                            "window": window,
                            "state": state,
                            "cells": n,
                            "genes": len(members),
                            "s_markers": len(refs[0]),
                            "g2m_markers": len(refs[1]),
                            "ring": ring,
                            "diameter": d,
                            "longest": life.max(initial=0),
                            "second": np.sort(life)[-2] if len(life) > 1 else 0,
                        }
                    )
                print(key, *(round(rec["ring"], 4) for rec in records[-2:]), flush=True)
    save_npz(OUT / "geometry.npz", **out)
    df = pd.DataFrame(records)
    df.to_csv(OUT / "scores.csv", index=False)
    print(df.groupby(["panel", "window", "state"]).ring.median().unstack())


if __name__ == "__main__":
    main()
