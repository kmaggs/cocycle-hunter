"""3D views of fixed synthetic examples. Separate from all reference fits and scores."""

import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

from .fitters import expression, principal_components
from .phase_metrics import TAU, circular_agreement
from .storage import FITS, HERE, INPUTS, ROOT, save_npz, sha256, write_json

EXAMPLES = {
    "cycle": ("circle_19001", "S"),
    "mixture": ("mixed_19001", "S"),
    "switch": ("switch_29001", "S"),
    "cycle_su": ("circle_19001", "SU"),
    "mixture_su": ("mixed_19001", "SU"),
}
NAMES = {"cycle": "Isolated cycle", "mixture": "Cycle + gradient", "switch": "Recurrent switch"}
DIRECTORY = HERE / "figures" / "embedding"
NEIGHBORS = 10


def arc90(phase):
    """Shortest circular arc in degrees containing at least 90% of the sample."""
    x = np.sort(np.asarray(phase) % TAU)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Need finite angles")
    offset = (9 * len(x) + 9) // 10 - 1
    widths = np.r_[x, x + TAU][offset : offset + len(x)] - x
    return float(np.rad2deg(widths.min()))


def alignment(phase, true):
    """Display only. Choose one reflection and one shift for the entire fit."""
    moments = np.exp(1j * (true - np.array([[1.0], [-1.0]]) * phase)).mean(axis=1)
    best = int(np.argmax(abs(moments)))
    return int(1 - 2 * best), float(np.angle(moments[best]))


def spectral(x):
    """Reproduce the package's three-mode corrected-resistance embedding with a fixed start."""
    import chunter as ch

    graph = csr_matrix(ch.compute_knn_adjacency(x, num_neighbors=NEIGHBORS), dtype=float)
    if connected_components(graph, directed=False, return_labels=False) != 1 or graph.diagonal().any():
        raise ValueError("Check disconnected graph or self-neighbors before plotting")
    degree = np.asarray(graph.sum(axis=1)).ravel()
    inv = 1 / np.sqrt(degree)
    scale = diags(inv)
    lap = eye(len(x)) - scale @ graph @ scale
    start = np.random.default_rng(76101).standard_normal(len(x))
    values, vectors = eigsh(lap, k=5, which="SM", v0=start)
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    mu = values[1:4]
    if abs(values[0]) > 1e-8 or min(mu) <= 1e-8 or np.min(np.diff(values)) < 1e-8:
        raise ValueError("Check the spectral subspace before plotting")
    # Fix signs without consulting phase or gradient labels.
    basis = vectors[:, 1:4]
    basis *= np.sign(basis[np.argmax(abs(basis), axis=0), np.arange(3)])
    coord = inv[:, None] * basis * ((1 - mu) / np.sqrt(mu))[None, :]
    # The public implementation has no v0 option. Require agreement up to eigenvector signs.
    original = ch.compute_effective_resistance_embedding(x, num_neighbors=NEIGHBORS, k=3)
    original *= np.sign((coord * original).sum(axis=0))
    np.testing.assert_allclose(coord, original, atol=1e-9, rtol=1e-7)
    return coord, {
        "eigenvalues": values.tolist(),
        "gap_after_three": float(values[4] - values[3]),
        "edges": graph.nnz // 2,
        "neighbors": NEIGHBORS,
        "max_embedding_difference": float(abs(coord - original).max()),
    }


def observed(key, layer):
    """Only the measured count features enter PCA, nearest neighbors and circular coordinates."""
    import anndata as ad

    import chunter as ch

    filename = INPUTS / (key + ".npz")
    method = "chunter_su" if layer == "SU" else "chunter"
    baseline = FITS / key / (method + ".npz")
    manifest = json.loads(baseline.with_suffix(".json").read_text())
    if manifest["status"] != "ok" or sha256(baseline) != manifest["output"] or sha256(filename) != manifest["inputs"]:
        raise ValueError("The reference PCA fit differs from the requested example")
    with np.load(filename) as f:
        x, depth = f["S"], f["depth"]
        genes = x.shape[1]
        if layer == "SU":
            x = np.column_stack([x, f["U"]])
            x = x[:, (x > 0).sum(axis=0) >= 3]
            depth = x.sum(axis=1)
    z = expression(x, depth)
    pcs = principal_components(z, n=3)
    with np.load(baseline) as f:
        pca_phase = f["phase"]
    ef, diagnostics = spectral(z)
    obj = ad.AnnData(z)
    obj.obsm["X_ef"] = ef
    ch.circular(obj, comp=[0, 1, 2], mode="ef", alpha=0.2)
    ef_phase = obj.obs["coords"].to_numpy() * TAU
    data = {"pca": pcs, "ef": ef, "pca_phase": pca_phase, "ef_phase": ef_phase}
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Invalid coordinates")
    return data, {
        **diagnostics,
        "genes": genes,
        "features": z.shape[1],
        "cells": len(z),
        "key": key,
        "layer": layer,
        "method": method,
        "pca_sha256": manifest["output"],
        "input_sha256": manifest["inputs"],
        "labels_sha256": manifest["truth_sha"],
    }


def prepare(folder=DIRECTORY):
    folder.mkdir(parents=True, exist_ok=True)
    index = {}
    for name, (key, layer) in EXAMPLES.items():
        print("Embedding", name, key, layer, flush=True)
        data, meta = observed(key, layer)
        labels = INPUTS / (key + ".truth.npz")
        if sha256(labels) != meta["labels_sha256"]:
            raise ValueError("Mismatched synthetic reference")
        with np.load(labels) as f:
            data["true"] = f["phase"].astype(float)
            data["row_id"] = f["ids"].astype(int)
            if key.startswith("mixed_"):
                data["gradient"] = f["arc"].astype(float)
        for geometry in ("pca", "ef"):
            angles = data[geometry + "_phase"]
            sign, shift = alignment(angles, data["true"])
            meta[geometry] = {
                "sign": sign,
                "shift": shift,
                "native": circular_agreement(angles, data["true"], ranks=False),
                "rank": circular_agreement(angles, data["true"]),
                "resultant": float(abs(np.exp(1j * angles).mean())),
            }
        path = folder / (name + ".npz")
        save_npz(path, **data)
        index[name] = {**meta, "sha256": sha256(path)}
        print(name, "agreement with true phase", meta["ef"], flush=True)
    write_json(
        folder / "examples.json",
        {
            "package_sha256": sha256(ROOT / "src/chunter/chunter.py"),
            "fitters_sha256": sha256(HERE / "fitters.py"),
            "examples": index,
        },
    )


def load(folder=DIRECTORY):
    root = Path(folder)
    manifest = json.loads((root / "examples.json").read_text())
    records = {}
    for name, (task, layer) in EXAMPLES.items():
        entry = manifest["examples"][name]
        path = root / (name + ".npz")
        if (task, layer) != (entry["key"], entry["layer"]) or sha256(path) != entry["sha256"]:
            raise ValueError("Wrong embedding files")
        if entry["features"] != entry["genes"] * (2 if layer == "SU" else 1):
            raise ValueError("Verify any feature loss before labeling the examples")
        with np.load(path) as f:
            data = dict(f)
        for space in ("ef", "pca"):
            if data[space].shape != (entry["cells"], 3):
                raise ValueError("Expected three embedding coordinates")
            r = entry[space]
            x = data[space + "_phase"]
            aligned = (r["sign"] * x + r["shift"]) % TAU
            np.testing.assert_allclose(np.mean(np.cos(aligned - data["true"])), r["native"], atol=1e-10)
            data[space + "_display"] = aligned
        records[name] = (data, entry)
    for suffix in ("", "_su"):
        for field in ("row_id", "true"):
            if not np.array_equal(records["cycle" + suffix][0][field], records["mixture" + suffix][0][field]):
                raise ValueError("Cycle and mixture cells must correspond")
    return records


if __name__ == "__main__":
    prepare()
    load()
