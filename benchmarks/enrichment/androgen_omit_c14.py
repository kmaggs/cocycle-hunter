"""Descriptive paired C14 omission check. Fit only the observed androgen panel."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from scipy.spatial.distance import pdist, squareform

from ..fitters import principal_components
from ..pilot150.low_memory import intervals
from ..regeneration import STAGES
from ..statistics import diameter_score, triplet_score, wrap
from ..storage import save_npz, sha256, write_json
from .androgen import DRAWS, HERE
from .androgen_grid import ARCHIVED
from .androgen_phase import key_for, recover
from .androgen_single import DESIGN, SINGLE
from .androgen_stages import SIZES
from .coverage import require
from .ties import move

OUT = ARCHIVED.out.parent / "omit-c14"
CACHE = HERE / "omit_c14"
LAYERS = {"single": SINGLE, "log": ARCHIVED}
C14 = STAGES.index("C14")
RETAINED = np.delete(np.arange(len(STAGES)), C14)
JOBS = list(product(SIZES, DRAWS, LAYERS))


def selection(design, n, draw):
    i = DRAWS.index(draw)
    stage = design["stage"][i, :n]
    keep = stage != C14
    lib = design["library"][i, :n]
    counts = np.bincount(2 * stage[keep] + lib[keep] - 1, minlength=22).reshape(-1, 2)
    np.testing.assert_array_equal(counts[RETAINED], np.full((10, 2), n // 22))
    require(keep.sum() == 10 * n // 11 and not counts[C14].any(), "Unexpected removal")
    return keep, stage, lib


def name(n, draw, layer):
    return f"{layer}_{n}_{draw}"


def refit(spec):
    n, draw, layer = spec
    with np.load(DESIGN) as g:
        keep, stage, lib = selection(g, n, draw)
        pos = g["pos"][DRAWS.index(draw), :n][keep]
        cols = g["genes93"][0]
        rows = g["rows"][DRAWS.index(draw), :n][keep]
    x = np.load(LAYERS[layer].cache / (layer + ".npy"), mmap_mode="r")
    pc = principal_components(np.ascontiguousarray(x[np.ix_(cols, pos)].T, dtype=float))
    k = len(pc) // 10
    xyz = move(pc, k, 6)
    distances = pdist(xyz)
    diameter = distances.max()
    h, _ = intervals(squareform(distances.astype(np.float32)), max_cells=max(SIZES))
    del distances
    ring = diameter_score(h[:, 1] - h[:, 0], diameter)
    ref = key_for(93, draw, n, "local")
    with np.load(LAYERS[layer].out / "geometry.npz") as a:
        original = float(a[ref + "_ring"])
    print(layer, n, len(pc), draw, "ring", round(original, 4), "->", round(ring, 4), flush=True)
    data = recover(xyz, h)
    save_npz(
        CACHE / (name(*spec) + ".npz"),
        rows=rows,
        cols=cols,
        stage=stage[keep],
        library=lib[keep],
        keep=keep,
        pc=pc,
        xyz=xyz,
        h=h,
        diameter=diameter,
        ring=ring,
        **data,
    )
    return spec


def run():
    receipt = {
        "design": sha256(DESIGN),
        "omitted": "C14",
        "genes": 93,
        "matched_controls": 0,
        "draws": DRAWS,
        "original_counts": SIZES,
    }
    for layer, study in LAYERS.items():
        meta = json.loads((study.out / "inputs.json").read_text())
        require(receipt["design"] == meta["design"], "Changed design")
        receipt[layer] = sha256(study.cache / (layer + ".npy"))
        require(receipt[layer] == meta[layer + "_hash"], "Changed expression")
        receipt[layer + "_geometry"] = sha256(study.out / "geometry.npz")
    write_json(OUT / "inputs.json", receipt)
    with ProcessPoolExecutor(4) as pool:
        require(list(pool.map(refit, JOBS)) == JOBS, "Incomplete refits")
    archive = {}
    for spec in JOBS:
        prefix = name(*spec)
        with np.load(CACHE / (prefix + ".npz")) as d:
            archive.update({prefix + "_" + k: d[k] for k in d.files})
    save_npz(OUT / "geometry.npz", **archive)


def paired(g, z, old, spec):
    n, draw, layer = spec
    keep, stage, lib = selection(g, n, draw)
    original = key_for(93, draw, n, "local")
    new = name(*spec)
    np.testing.assert_array_equal(z[new + "_keep"], keep)
    np.testing.assert_array_equal(z[new + "_stage"], stage[keep])
    np.testing.assert_array_equal(z[new + "_library"], lib[keep])
    np.testing.assert_array_equal(z[new + "_cols"], g["genes93"][0])
    np.testing.assert_array_equal(z[new + "_rows"], g["rows"][DRAWS.index(draw), :n][keep])
    out = []
    for store, tag, s in [(old[layer], original, stage), (z, new, stage[keep])]:
        f = {k: store[tag + "_" + k] for k in ("xyz", "h", "diameter", "ring", "phase", "trace", "support")}
        f["stage"] = s
        require(len(f["xyz"]) == len(s) == len(f["phase"]), "Length mismatch")
        out.append(f)
    return out


def evaluate(f):
    from ..embedding import arc90
    from .androgen_single_audit import measure

    x, h, t, stage, phase = (f[k] for k in ("xyz", "h", "trace", "stage", "phase"))
    ok = np.isfinite(phase)
    np.testing.assert_array_equal(ok, f["support"])
    turns = np.diff(phase[np.r_[t, t[0]]])
    np.testing.assert_allclose(abs(((turns + 0.5) % 1 - 0.5).sum()), 1.0)
    m = measure(x, h, t, stage)
    np.testing.assert_allclose(m["diameter"], f["diameter"])
    np.testing.assert_allclose(diameter_score(h[:, 1] - h[:, 0], m["diameter"]), f["ring"])
    u = np.exp(2j * np.pi * phase)
    means = np.array([u[ok & (stage == i)].mean() if np.any(ok & (stage == i)) else np.nan for i in range(len(STAGES))])
    angles = np.angle(means)
    np.testing.assert_array_equal(np.isfinite(angles), np.isin(np.arange(len(STAGES)), stage))
    require((abs(means[RETAINED]) > 1e-12).all(), "Undefined mean")
    dist = np.rad2deg(abs(wrap(angles - angles[0])))
    return dict(
        cells=len(stage),
        ring=float(f["ring"]),
        **m,
        order10=triplet_score(angles[RETAINED]),
        c28_deg=dist[STAGES.index("C28")],
        r28_deg=dist[STAGES.index("R28")],
        support=ok.mean(),
        arc90_deg=arc90(phase[ok] * 2 * np.pi),
    )


def readout():
    import pandas as pd

    receipt = json.loads((OUT / "inputs.json").read_text())
    require(receipt["design"] == sha256(DESIGN), "Wrong design")
    for layer, study in LAYERS.items():
        require(receipt[layer + "_geometry"] == sha256(study.out / "geometry.npz"), "Changed reference fits")
    records = []
    with (
        np.load(DESIGN) as g,
        np.load(OUT / "geometry.npz") as z,
        np.load(SINGLE.out / "geometry.npz") as s,
        np.load(ARCHIVED.out / "geometry.npz") as a,
    ):
        for spec in JOBS:
            n, d, layer = spec
            for label, f in zip(("all", "omit_C14"), paired(g, z, {"single": s, "log": a}, spec), strict=True):
                records.append(dict(input=layer, initial=n, draw=d, fit=label, **evaluate(f)))
    df = pd.DataFrame(records)
    df.to_csv(OUT / "observed.csv", index=False)
    cols = [
        "ring",
        "order10",
        "diameter",
        "path_fraction",
        "contrast",
        "contrast_over_path_diameter",
        "c28_deg",
        "r28_deg",
        "support",
        "arc90_deg",
    ]
    med = df.groupby(["input", "initial", "fit", "cells"], sort=False)[cols].median()
    med.to_csv(OUT / "medians.csv")
    print(med.round(4).to_string())
    for layer in LAYERS:
        r = df[df.input == layer].pivot(index=["initial", "draw"], columns="fit", values="ring")
        print(layer, "increases", int((r.omit_C14 > r["all"]).sum()), "of", len(r))
    return df


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--readout-only", action="store_true")
    if not cli.parse_args().readout_only:
        run()
    readout()
