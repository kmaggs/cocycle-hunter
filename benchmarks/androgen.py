"""Display the first matched regeneration draw in PC and diffusion coordinates."""

import hashlib
import json

import numpy as np

from .embedding import DIRECTORY, spectral
from .fitters import expression, principal_components
from .storage import FITS, INPUTS, save_npz, sha256, write_json


def embed(pcs):
    """Three nonconstant right eigenvectors of the same time-one walk as the synthetic example."""
    ef, graph = spectral(pcs)
    mu = np.asarray(graph["eigenvalues"][1:4])
    return ef * np.sqrt(mu), graph


def prepare(task, stem):
    path = INPUTS / (task + ".npz")
    truth = INPUTS / (task + ".truth.npz")
    ref = json.loads((FITS / task / "pca.json").read_text())
    if (
        ref["inputs"] != sha256(path)
        or ref["truth_sha"] != sha256(truth)
        or ref["output"] != sha256(FITS / task / "pca.npz")
    ):
        raise ValueError("Input or fitted order changed")
    with np.load(path) as x:
        z = expression(x["S"], x["depth"])
        pcs = principal_components(z)
        fraction = pcs.var(axis=0) / z.var(axis=0).sum()
    with np.load(FITS / task / "pca.npz") as fit:
        np.testing.assert_allclose(pcs[:, 0], fit["linear"], atol=1e-7)
        np.testing.assert_allclose(np.arctan2(pcs[:, 1], pcs[:, 0]), fit["phase"], atol=1e-7)
    diffusion, graph = embed(pcs)
    if not np.isfinite(diffusion).all():
        raise ValueError("Nonfinite diffusion scores")
    stages = json.loads((INPUTS / "prostate.json").read_text())["stages"]
    with np.load(truth) as y:
        stage, library = y["stage"], y["library"]
        if not np.all(np.bincount(stage * 2 + library - 1, minlength=22) == 50) or len(stages) != 11:
            raise ValueError("Unexpected sampling")
        ids = np.array([hashlib.sha256(s.encode()).hexdigest()[:24] for s in y["ids"]])
        genes = y["genes"]
    file = DIRECTORY / (stem + ".npz")
    save_npz(file, pca=pcs, diffusion=diffusion, stage=stage, library=library, id_hash=ids, genes=genes)
    record = {
        "task": task,
        "cells": len(pcs),
        "genes": len(genes),
        "stages": stages,
        "graph": graph,
        "explained": fraction.tolist(),
        "sha256": sha256(file),
        "features": sha256(path),
        "labels": sha256(truth),
    }
    write_json(file.with_suffix(".json"), record)
    print(stem, record, flush=True)
    return ids


if __name__ == "__main__":
    primary = prepare("prostate_49001", "androgen")
    legacy = prepare("prostate_legacy_49001", "androgen_29")
    np.testing.assert_array_equal(primary, legacy)
