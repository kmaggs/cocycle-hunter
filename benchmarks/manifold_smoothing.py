"""One exploratory normal smoothing step on the saved 150-gene isolated cycle."""

import json

import numpy as np
from ripser import ripser
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from .embedding import DIRECTORY, arc90
from .phase_metrics import TAU, circular_agreement
from .storage import save_npz, sha256, write_json

SOURCE = DIRECTORY / "half_panel.npz"
ARCHIVE = DIRECTORY / "manifold_150.npz"
K = 55  # round(sqrt(3000)), excluding the cell itself
STEP = 0.5


def smooth(points):
    """Simultaneous mean shifts restricted to local normal planes. No angle information."""
    d, idx = cKDTree(points).query(points, k=K + 1)
    if not np.array_equal(idx[:, 0], np.arange(len(points))) or np.any(d[:, 1] <= 0):
        raise ValueError("Nonunique cells in coordinate space")
    local = points[idx[:, 1:]]
    radius = d[:, -1]
    weights = np.exp(-0.5 * (d[:, 1:] / radius[:, None]) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    mean = np.einsum("ij,ijk->ik", weights, local)
    centered = local - mean[:, None, :]
    covariance = np.einsum("ij,ijk,ijl->ikl", weights, centered, centered)
    eigvals, eigvecs = np.linalg.eigh(covariance)
    tangent = eigvecs[:, :, -1]
    delta = mean - points
    normal = delta - (delta * tangent).sum(1, keepdims=True) * tangent
    after = points + STEP * normal
    np.testing.assert_allclose(((after - points) * tangent).sum(1), 0, rtol=0, atol=1e-12)
    return {"after": after, "tangent": tangent, "local_variances": eigvals, "radius": radius}


def analyze(points):
    """Retain diagrams from the same Ripser call used for the benchmark cHunter fit."""
    import chunter as ch

    ph = ripser(points, maxdim=1, coeff=3, do_cocycles=True)
    h0, h1 = ph["dgms"]
    if len(h1) < 2 or not np.isfinite(h1).all() or np.any(h1[:, 1] <= h1[:, 0]):
        raise ValueError("Unexpected H1 diagram")
    angles = ch.weighted_circular_coordinate(
        ph, ripser_result=True, weight_ft=ch.weight_ft_0(k=3, alpha=0.2), return_aux=True
    )[1]
    return {"h0": h0, "h1": h1, "phase": (angles % 1) * TAU}


def summary(points, diagram, phase, truth):
    life = diagram[:, 1] - diagram[:, 0]
    i, j = np.argsort(life)[-2:][::-1]
    diameter = float(pdist(points).max())
    return {
        "h1_features": len(life),
        "birth": float(diagram[i, 0]),
        "death": float(diagram[i, 1]),
        "top": float(life[i]),
        "second": float(life[j]),
        "top_over_second": float(life[i] / life[j]),
        "diameter": diameter,
        "top_over_diameter": float(life[i] / diameter),
        "native": circular_agreement(phase, truth, ranks=False),
        "rank": circular_agreement(phase, truth),
        "arc90_deg": arc90(phase),
    }


def run():
    meta = json.loads(SOURCE.with_suffix(".json").read_text())
    original = json.loads((DIRECTORY / "examples.json").read_text())["examples"]["cycle"]
    if (original["key"], original["layer"]) != ("circle_19001", "S"):
        raise ValueError("Expected the first isolated draw, spliced RNA")
    if sha256(SOURCE) != meta["output_sha256"] or any(
        meta[f] != original[f] for f in ("input_sha256", "labels_sha256")
    ):
        raise ValueError("Archived subset does not match the original draw")
    with np.load(SOURCE) as src:
        before = src["pca"]
    if before.shape != (3000, 3) or meta["genes"] != 150 or not np.isfinite(before).all():
        raise ValueError("Expected the original 3D scores from the 150-gene subset")
    out = dict(before=before, **smooth(before))
    for key in ("before", "after"):
        print("Fitting", key, flush=True)
        out.update({key + "_" + f: v for f, v in analyze(out[key]).items()})
    with np.load(SOURCE) as src:
        np.testing.assert_allclose(np.sort(np.diff(out["before_h1"]).ravel())[::-1], src["pca_lifetimes"], atol=1e-6)
        # The iterative least-squares solve varies slightly across BLAS backends.
        np.testing.assert_allclose(np.exp(1j * out["before_phase"]), np.exp(1j * src["pca_phase"]), rtol=0, atol=1e-5)
        out.update({name: src[name] for name in ("true", "row_id", "genes")})
    results = {
        key: summary(out[key], out[key + "_h1"], out[key + "_phase"], out["true"]) for key in ("before", "after")
    }
    displacement = np.linalg.norm(out["after"] - before, axis=1)
    info = {
        "draw": 19001,
        "layer": "S",
        "cells": len(before),
        "genes": len(out["genes"]),
        "input_sha256": sha256(SOURCE),
        "neighbors": K,
        "step": STEP,
        "passes": 1,
        "tangent_dimension": 1,
        "kernel": "Gaussian with sigma equal to distance to neighbor k, self excluded",
        "filtration": "Euclidean Vietoris-Rips, F3",
        "results": results,
        "median_displacement": float(np.median(displacement)),
    }
    save_npz(ARCHIVE, **out)
    info["output_sha256"] = sha256(ARCHIVE)
    write_json(ARCHIVE.with_suffix(".json"), info)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    run()
