"""Replay the manuscript on March inputs, then change the transform or selected features."""

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from ripser import ripser
from scipy import sparse
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity, NearestNeighbors
from threadpoolctl import threadpool_limits

from ...storage import save_npz, sha256, write_json
from ..androgen_stages import MAGIC
from ..coverage import LEGACY, require
from .core import CACHE, ROOT
from .prepare import ARCHIVE, CELLS, SINGLE

PAPER = {
    "Androgen Response": "0.1629",
    "Cholesterol Homeostasis": "0.0940",
    "Myogenesis": "0.0690",
    "Estrogen Response Late": "0.0300",
    "E2F Targets": "0.0286",
    "KRAS Signaling Dn": "0.0254",
    "TGF-beta Signaling": "0.0197",
    "Xenobiotic Metabolism": "0.0187",
    "Coagulation": "0.0160",
    "Apoptosis": "0.0147",
}
OUT = ROOT / "historical"
WORK = CACHE / "historical"
RECIPES = ("march", "replayed", "fixed", "refit")


def global_filter(x):
    pcs = PCA(n_components=50, svd_solver="arpack", random_state=0).fit_transform(x).astype("float32")[:, :5]
    require(np.isfinite(pcs).all(), "Global PCs")
    keep = np.arange(len(x))
    for _ in range(20):
        y = pcs[keep]
        distances = NearestNeighbors(n_neighbors=30).fit(y).kneighbors(y)[0]
        density = np.exp(-0.5 * (distances / 0.3) ** 2).sum(axis=1)
        low, high = np.percentile(density, [0.4, 90])
        keep = keep[(low < density) & (density < high)]
    return keep


def fitted_matrix(recipe, legacy, d, mask, details):
    from anndata.io import read_elem

    with h5py.File(legacy) as f:
        np.testing.assert_array_equal(d["names"][d["historic"]], f["var/_index"].asstr()[:])
        if recipe == "march":
            return f["X"][:]
        if recipe == "replayed":
            # Feed MAGIC the actual March matrix. Check differences vs the other archive.
            x = read_elem(f["layers/log1p_10k"]).tocsr()
            diff = x - sparse.load_npz(ARCHIVE)[:, mask]
            details.update(differing_entries=int(diff.nnz), max_abs_log_difference=float(abs(diff).max()))
            require(abs(diff).max() < 1e-6, "March source mismatch")
        else:
            x = sparse.load_npz(SINGLE)[:, mask]
    import magic

    fit = magic.MAGIC(**MAGIC).fit(x)
    p = fit.diff_op.tocsr()
    np.testing.assert_allclose(p.sum(1).A1, 1.0, atol=1e-6)
    require(p.shape == (17444, 17444) and p.data.min() >= 0, "Invalid MAGIC transition matrix")
    # At t=1 the transition matrix applied to the full expression is the exact solver.
    y = p @ x.toarray()
    idx = np.flatnonzero(d["mapped"][list(d["terms"]).index("Androgen Response")][mask])
    ref = np.asarray(fit.transform(genes=idx.tolist()))
    np.testing.assert_allclose(ref, y[:, idx], atol=1e-6)
    details.update(magic=MAGIC, max_abs_operator_error=float(np.abs(ref - y[:, idx]).max()), nnz=int(p.nnz))
    sparse.save_npz(WORK / f"{recipe}_operator.npz", p)
    if recipe == "replayed":
        with h5py.File(legacy) as f:
            original = f["X"][:]
        details["relative_change"] = float(np.linalg.norm(original - y) / np.linalg.norm(original))
    return y


def filter_cells(recipe, legacy, d):
    mask = d["single_historic" if recipe == "refit" else "historic"]
    details = {
        "recipe": recipe,
        "hvg": int(mask.sum()),
        "March": LEGACY,
        "design": sha256(CELLS),
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("numpy", "scipy", "scikit-learn", "ripser", "magic-impute", "graphtools")
        },
    }
    print(recipe, "fitting", details["hvg"], flush=True)
    x = fitted_matrix(recipe, legacy, d, mask, details)
    require(x.shape == (17444, mask.sum()) and np.isfinite(x).all(), "Invalid expression")
    kept = global_filter(x)
    if recipe == "march":
        require(len(kept) == 1933, "Historical density filter drift")
    small = np.ascontiguousarray(x[kept])
    np.save(WORK / (recipe + ".npy"), small)
    details.update(selected=len(kept), matrix=sha256(WORK / (recipe + ".npy")))
    print(recipe, "after global filtering", len(kept), flush=True)
    write_json(OUT / (recipe + ".json"), details)
    save_npz(OUT / (recipe + "_design.npz"), selected=kept, columns=np.flatnonzero(mask))
    return small, mask, kept


def score(x, fixed=None):
    require(x.shape[1] > 2, "Insufficient genes for historical PCA")
    y = PCA(n_components=2, svd_solver="arpack", random_state=0).fit_transform(x).astype("float32")
    require(np.isfinite(y).all(), "Nonfinite local PCs")
    if fixed is None:
        density = np.exp(KernelDensity(kernel="gaussian", bandwidth=0.2).fit(y).score_samples(y))
        lo, hi = np.percentile(density, [5, 100])
        ix = np.flatnonzero((lo < density) & (density < hi))
    else:
        ix = fixed
    filtered = y[ix]
    diameter = float(pdist(filtered).max())
    h = ripser(filtered, maxdim=1, coeff=2)["dgms"][1]
    require(diameter > 0 and np.isfinite(h).all(), "Invalid historical diagram")
    life = np.sort(h[:, 1] - h[:, 0])[::-1]
    contrast = float(life[0] - 98 * sum(pi / (99**i) for i, pi in enumerate(life[1:6], 1))) if len(life) else 0.0
    stats = {
        "kept": len(ix),
        "diameter": diameter,
        "contrast": contrast,
        "intervals": len(h),
        "score99": contrast / (diameter * np.sqrt(3) / 2),
    }
    return stats, {"pc": y, "ix": ix, "h": h.astype(np.float32)}


def run(legacy, recipes):
    origin = json.loads((ROOT / "inputs.json").read_text())
    require(sha256(legacy) == LEGACY and sha256(CELLS) == origin["design"], "Changed inputs")
    for src in (ARCHIVE, SINGLE):
        require(sha256(src) == origin["expression"][src.name], "Changed log input")
    with np.load(CELLS) as f:
        d = dict(f)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for recipe in recipes:
        start = time.monotonic()
        x, mask, ids = filter_cells(recipe, legacy, d)
        rows, archive = [], {}
        # Test the ten displayed pathways first, then all other Hallmarks.
        order = sorted(range(50), key=lambda j: d["terms"][j] not in PAPER)
        for step, j in enumerate(order, 1):
            name = str(d["terms"][j])
            ix = np.flatnonzero(d["mapped"][j][mask])
            stats, arrays = score(x[:, ix])
            if recipe == "march" and name in PAPER:
                print(name, stats["score99"], "printed", PAPER[name], flush=True)
                require(f"{stats['score99']:.4f}" == PAPER[name], "Failed to reproduce displayed score")
            rows.append(
                {"recipe": recipe, "panel": j, "pathway": name, "genes": len(ix), "global_cells": len(ids), **stats}
            )
            archive.update({f"p{j:02}_" + k: v for k, v in arrays.items()})
            if step % 10 == 0:
                print(recipe, step, round(time.monotonic() - start, 1), "s", flush=True)
        table = pd.DataFrame(rows)
        table["rank"] = table.score99.rank(ascending=False)
        table.sort_values("rank").to_csv(OUT / f"{recipe}.csv", index=False)
        save_npz(OUT / f"{recipe}.npz", **archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--legacy", type=Path, required=True)
    cli.add_argument("--recipes", choices=RECIPES, nargs="+", default=RECIPES)
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        run(args.legacy, args.recipes)
