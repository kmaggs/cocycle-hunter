"""Hold both historical cell filters fixed while changing the MAGIC input layer."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import sparse
from threadpoolctl import threadpool_limits

from ...storage import save_npz, sha256
from ..coverage import LEGACY, require
from .historical import OUT, WORK, score
from .prepare import SINGLE
from .screen import design


def cross(legacy):
    require(sha256(legacy) == LEGACY, "March input")
    d = design()
    results = []
    arrays = {}
    for source, target in [("fixed", "replayed"), ("replayed", "fixed")]:
        with np.load(OUT / (source + "_design.npz")) as a, np.load(OUT / (target + "_design.npz")) as b:
            original = a["selected"]
            shared = b["selected"]
            np.testing.assert_array_equal(a["columns"], b["columns"])
            np.testing.assert_array_equal(b["columns"], np.flatnonzero(d["historic"]))
        print(source, target, "shared globally", np.intersect1d(original, shared).size, flush=True)
        if source == "fixed":
            log = sparse.load_npz(SINGLE)[:, d["historic"]]
        else:
            with h5py.File(legacy) as f:
                log = read_elem(f["layers/log1p_10k"]).tocsr()
        p = sparse.load_npz(WORK / (source + "_operator.npz"))
        full = p @ log.toarray()
        np.testing.assert_array_equal(full[original], np.load(WORK / (source + ".npy")))
        x = np.ascontiguousarray(full[shared])
        del full, log
        with np.load(OUT / (target + ".npz")) as mask:
            for j, name in enumerate(d["terms"]):
                ix = mask[f"p{j:02}_ix"]
                cols = np.flatnonzero(d["mapped"][j][d["historic"]])
                stats, y = score(x[:, cols], fixed=ix)
                np.testing.assert_array_equal(y["ix"], ix)
                results.append(
                    {"input": source, "masks": target, "panel": j, "pathway": name, "genes": len(cols), **stats}
                )
                arrays.update({f"{source}_{j:02}_{k}": v for k, v in y.items()})
                if (j + 1) % 10 == 0:
                    print(source, j + 1, flush=True)
    t = pd.DataFrame(results)
    require(len(t) == 100 and (t.kept > 0).all(), "Crossed comparison incomplete")
    t["rank"] = t.groupby("input").score99.rank(ascending=False)
    t.sort_values(["input", "rank"]).to_csv(OUT / "crossed.csv", index=False)
    save_npz(OUT / "crossed.npz", **arrays)
    print(t.loc[t.pathway == "Androgen Response"].to_string(index=False), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--legacy", type=Path, required=True)
    with threadpool_limits(limits=1):
        cross(cli.parse_args().legacy)
