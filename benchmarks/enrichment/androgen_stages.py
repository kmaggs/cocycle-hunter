"""Freeze the all-stage cells, matched genes and a single global MAGIC operator."""

import argparse
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import save_npz as save_sparse

from ..luminal import paired_draw, population
from ..prostate import ANNOTATIONS, LABEL_HASH, gene_symbols
from ..storage import DOWNLOADS, save_npz, sha256, write_json
from .androgen import DRAWS, HERE
from .coverage import require
from .early_hvg import OUT as EARLY
from .early_hvg import RAW
from .early_null import bins

OUT = Path(__file__).parent / "androgen-pilot" / "all-stages"
CACHE = HERE / "all_stages"
SIZES = (1100, 2200, 4400)
PANELS = (29, 93)
B = 99
SEED = (20261218, 17444, 93)
LEGACY = "b99acc0e2541801da8408ab2cabc0bd9e083e31abb401419cd11ac7039220f02"
MAGIC = {
    "knn": 4,
    "t": 1,
    "decay": 1,
    "n_pca": 100,
    "solver": "exact",
    "random_state": 240308,
    "n_jobs": 4,
    "verbose": False,
}


def nested(frame, seed):
    """Extend a previous draw in random order, preserving every library total."""
    selected = paired_draw(frame, seed)[1]
    rng = np.random.default_rng([seed, *SEED])
    for extra in (50, 100):
        append = [
            rng.choice(np.setdiff1d(ix, selected), extra, replace=False)
            for ix in frame.groupby("batchID", sort=True).indices.values()
        ]
        selected = np.r_[selected, rng.permutation(np.concatenate(append))]
    require(len(np.unique(selected)) == 4400, "Repeated cells")
    for n in SIZES:
        np.testing.assert_array_equal(frame.iloc[selected[:n]].batchID.value_counts().values, np.repeat(n // 22, 22))
    return selected


def randomize(strata, top, hvg):
    """Apply each permutation to both observed panels."""
    pools = [np.flatnonzero(strata == i) for i in np.unique(strata)]
    rng = np.random.default_rng(SEED)
    cases = np.empty((B + 1, len(top)), dtype=int)
    cases[0] = np.sort(top)
    for j in range(1, B + 1):
        assignment = np.arange(len(strata))
        for ix in pools:
            assignment[ix] = rng.permutation(ix)
        cases[j] = np.sort(assignment[top])
    small = cases[hvg[cases]].reshape(B + 1, 29)
    result = {"genes29": small, "genes93": cases}
    for label, panels in result.items():
        require(np.all(np.diff(panels, axis=1) > 0), "Repeated genes")
        require(np.all(np.sort(strata[panels], axis=1) == np.sort(strata[panels[0]])), "Strata mismatch")
        groups, counts = np.unique(strata[panels[0]], return_counts=True)
        caps = np.array([(strata == g).sum() for g in groups])
        print(label, len(groups), "strata, fixed genes", counts[caps == counts].sum(), flush=True)
    return result


def operator(x, observed, historical):
    import magic

    fit = magic.MAGIC(**MAGIC).fit(x)
    p = fit.diff_op.tocsr()
    np.testing.assert_allclose(np.asarray(p.sum(1)).ravel(), 1, atol=1e-6)
    require(p.data.min() >= 0 and p.shape == (17444, 17444), "Graph invalid")
    projected = p @ x[:, observed].toarray()
    exact = np.asarray(fit.transform(genes=observed.tolist()))
    np.testing.assert_allclose(projected, exact, atol=1e-6)
    difference = np.abs(historical - projected)
    stats = {
        "settings": MAGIC,
        "graph_features": int(x.shape[1]),
        "graph_cells": int(p.shape[0]),
        "nnz": int(p.nnz),
        "max_error_vs_magic_api": float(np.max(np.abs(projected - exact))),
        "max_abs_vs_archive": float(difference.max()),
        "mean_abs_vs_archive": float(difference.mean()),
        "relative_l2_vs_archive": float(np.linalg.norm(difference) / np.linalg.norm(historical)),
        "versions": {s: version(s) for s in ["magic-impute", "graphtools", "scikit-learn", "numpy", "scipy"]},
    }
    print(stats, flush=True)
    save_sparse(CACHE / "operator.npz", p)
    return p, stats


def prepare(raw, legacy):
    from anndata.io import read_elem

    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    paths = [(raw, RAW), (legacy, LEGACY), (DOWNLOADS / ANNOTATIONS, LABEL_HASH)]
    for path, expected in paths:
        require(sha256(path) == expected, f"Unexpected {path.name}")
    frame = population(pd.read_csv(DOWNLOADS / ANNOTATIONS, sep="\t"))
    require(len(frame) == 16813, "Changed cohort")
    rows = np.stack([nested(frame, seed) for seed in DRAWS])
    with np.load(HERE / "reference.npz") as r:
        np.testing.assert_array_equal(rows[:, :1100], r["rows"])
        np.testing.assert_array_equal(frame.sampleID.to_numpy()[rows[:, :1100]], r["ids"])
    with np.load(HERE / "design.npz") as g:
        genes = g["names"].astype(str)
        top = g["target"]
        freq = g["freq"]
    mapped, original, _ = gene_symbols()
    require(
        len(genes) == 12982 and len(top) == 93 and np.array_equal(top, np.flatnonzero(np.isin(genes, mapped))),
        "Wrong target",
    )
    with h5py.File(raw) as h:
        obs = read_elem(h["obs"])
        names = read_elem(h["var"]).index
        x = read_elem(h["layers/log1p_10k"]).tocsr()
    ix = obs.index.get_indexer(frame.sampleID)
    require(ix.min() >= 0 and len(np.unique(ix)) == len(ix), "Missing cells")
    np.testing.assert_array_equal(obs.iloc[ix].batchID.to_numpy(), frame.batchID.to_numpy())
    np.testing.assert_array_equal(obs.iloc[ix].FullType.to_numpy(), frame.predType.to_numpy())
    np.testing.assert_array_equal(obs.iloc[ix].timepoint.str[1:3].astype(int).to_numpy(), frame.stage.to_numpy())
    require(set(obs.loc[~obs.index.isin(frame.sampleID), "batchID"]) == {"T00_Unsorted_1"}, "Other samples")
    with h5py.File(legacy) as h:
        np.testing.assert_array_equal(h["obs/_index"].asstr()[:], obs.index)
        features = pd.Index(h["var/_index"].asstr()[:])
        graph_input = read_elem(h["layers/log1p_10k"]).tocsr()
        require(graph_input.shape == (17444, 2359) and features.is_unique, "Graph input")
        gx = names.get_indexer(features)
        require(gx.min() >= 0 and (x[:, gx] != graph_input).nnz == 0, "Wrong log input")
        oi = np.flatnonzero(features.isin(original))
        historical = h["layers/magic"][:, oi]
    hvg = np.isin(genes, features)
    require(hvg.sum() == 2257 and set(genes[top][hvg[top]]) == set(original), "Panels not nested")
    cols = names.get_indexer(genes)
    require(cols.min() >= 0 and np.all(np.diff(genes.argsort()) == 1), "Unmatched eligibility")
    with np.load(EARLY / "geometry.npz") as source:
        markers = {key: source[key + "_genes"] for key in ["s", "g2m"]}
    marker_values = {}
    for key, ms in markers.items():
        require(not np.isin(ms, genes[top]).any() and not np.isin(ms, features).any(), "Marker leakage")
        mc = names.get_indexer(ms)
        require(mc.min() >= 0, "Missing markers")
        marker_values[key + "_genes"] = ms
        marker_values[key] = np.asarray(x[:, mc].astype(float).mean(1)).ravel()[ix[rows]]
    print("Verified source rows, cohort, probes and 29- and 93-gene panels", flush=True)
    p, stats = operator(graph_input, oi, historical)
    stats["average_weight_on_extra_631"] = float(p[ix][:, ~obs.index.isin(frame.sampleID)].sum() / len(ix))
    stats["graph_hash"] = sha256(CACHE / "operator.npz")
    stats["inputs"] = {a.name: b for a, b in paths}
    # Store only the cells used by this pilot, in gene-major order for later panel access.
    used, reverse = np.unique(rows.ravel(), return_inverse=True)
    si = ix[used]
    data = {}
    for name in ("log", "magic"):
        data[name] = np.lib.format.open_memmap(
            CACHE / (name + ".npy"), mode="w+", shape=(len(genes), len(used)), dtype=float
        )
    mean, detection = np.empty(len(genes)), np.empty(len(genes))
    xp = x[:, cols].tocsc()
    ps = p[si]
    for a in range(0, len(genes), 256):
        block = slice(a, a + 256)
        z = xp[:, block].toarray()
        mean[block] = z[ix].mean(0, dtype=float)
        detection[block] = np.count_nonzero(z[ix], axis=0) / len(ix)
        data["log"][block] = z[si].T
        data["magic"][block] = (ps @ z).T
    np.testing.assert_allclose(detection, freq, atol=1e-12)
    for k, mat in data.items():
        mat.flush()
        stats[k + "_hash"] = sha256(CACHE / (k + ".npy"))
    # Separate quantiles within each HVG status preserve panel selection along with abundance.
    strata = np.zeros(len(genes), dtype=int)
    for group in (False, True):
        mask = hvg == group
        strata[mask] = 400 * int(group) + 20 * bins(mean[mask]) + bins(detection[mask])
    sets = randomize(strata, top, hvg)
    for k, g in sets.items():
        for label, v in (("mean", mean), ("detection", detection)):
            vals = v[g].mean(1)
            print(k, label, vals[0], "control range", np.quantile(vals[1:], [0, 0.5, 1]), flush=True)
    save_npz(
        CACHE / "mapping.npz",
        ids=frame.sampleID.to_numpy(dtype=str)[rows],
        archive=ix[rows],
        hvg=features.to_numpy(dtype=str),
    )
    save_npz(
        OUT / "design.npz",
        genes=genes,
        hvg=hvg,
        mean=mean,
        detection=detection,
        strata=strata,
        seed=np.array(SEED),
        rows=rows,
        pos=reverse.reshape(rows.shape),
        draws=np.array(DRAWS),
        **{key: frame[key].to_numpy()[rows] for key in ["stage", "library", "subtype"]},
        **marker_values,
        **sets,
    )
    stats["design"] = sha256(OUT / "design.npz")
    write_json(OUT / "inputs.json", stats)
    print("Frozen", stats["design"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("legacy", type=Path)
    args = cli.parse_args()
    prepare(args.raw, args.legacy)
