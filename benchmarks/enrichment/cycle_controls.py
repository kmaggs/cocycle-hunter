"""Compare balanced time windows and historical pre/post MAGIC layers on identical cells."""

import sys

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ..fitters import principal_components
from ..pilot150.low_memory import diagram
from ..statistics import diameter_score
from ..storage import save_npz, sha256
from .androgen import DRAWS, HERE
from .cell_cycle import OUT, PANELS
from .coverage import LEGACY, require
from .ties import move


def equal_n(stage, library, seed):
    rng = np.random.default_rng([seed, 20261218])
    ids = stage * 2 + library
    levels = np.unique(ids)
    require(len(levels) == 22, "Library count")
    extra = rng.choice(levels, 16, replace=False)
    return np.sort(
        np.concatenate([rng.choice(np.flatnonzero(ids == i), size=22 + int(i in extra), replace=False) for i in levels])
    )


def main(archive):
    require(sha256(archive) == LEGACY, "Historical matrix mismatch")
    with np.load(HERE / "design.npz") as d:
        names = pd.Index(d["names"])
    with np.load(HERE / "reference.npz") as r:
        ids = r["ids"]
    z = np.load(HERE / "residuals.npy", mmap_mode="r")
    with np.load(OUT / "geometry.npz") as data:
        targets = {label: data[label + "_genes"] for label in PANELS}
        stage, lib = data["stage"], data["library"]
        early = [data[f"original_{seed}_early_rows"] for seed in DRAWS]
    with h5py.File(archive) as h:
        rows = pd.Index(h["obs/_index"].asstr()[:]).get_indexer(ids.ravel()).reshape(ids.shape)
        col = pd.Index(h["var/_index"].asstr()[:]).get_indexer(targets["original"])
        require(min(rows.min(), col.min()) >= 0, "Incomplete historical matches")
        a = h["layers/log1p_10k"]
        x = csr_matrix((a["data"][:], a["indices"][:], a["indptr"][:]), shape=h["X"].shape)
        before = x[:, col].toarray()[rows].astype(float)
        post = h["layers/magic"][:][:, col][rows].astype(float)
        np.testing.assert_allclose(post, h["X"][:][:, col][rows], atol=1e-6)
    clouds = {}
    records = []
    for j, seed in enumerate(DRAWS):
        windows = {"balanced": equal_n(stage[j], lib[j], seed), "early": early[j], "all": np.arange(1100)}
        clouds[f"balanced_{seed}_rows"] = windows["balanced"]
        for label in PANELS:
            ix = names.get_indexer(targets[label])
            require(ix.min() >= 0, "Missing genes")
            recipes = {"residual": z[j][:, ix]}
            if label == "original":
                recipes.update(pre_magic=before[j], magic=post[j])
            for window, r in windows.items():
                for method, arr in recipes.items():
                    if method == "residual" and window != "balanced":
                        continue
                    x = principal_components(arr[r])
                    y = move(x, len(x) // 10, 6)
                    for state, cloud in [("before", x), ("after", y)]:
                        h, d = diagram(cloud)
                        score = diameter_score(h[:, 1] - h[:, 0], d)
                        key = f"{label}_{seed}_{window}_{method}_{state}"
                        clouds[key] = cloud
                        clouds[key + "_h"] = h
                        records.append(
                            {
                                "panel": label,
                                "draw": seed,
                                "window": window,
                                "cells": len(r),
                                "method": method,
                                "state": state,
                                "ring": score,
                                "diameter": d,
                            }
                        )
    df = pd.DataFrame(records)
    df.to_csv(OUT / "controls.csv", index=False)
    save_npz(OUT / "controls.npz", **clouds)
    print(df.groupby(["panel", "method", "window", "state"]).ring.median().unstack().to_string())


if __name__ == "__main__":
    main(sys.argv[1])
