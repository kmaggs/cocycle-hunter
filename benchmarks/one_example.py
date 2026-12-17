"""One illustrative comparison on the first isolated cycle. No selection by agreement."""

import json

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from .embedding import DIRECTORY, NEIGHBORS, arc90
from .fitters import chunter
from .phase_metrics import circular_agreement
from .storage import save_npz, sha256, write_json


def variants(points):
    """Separate local Gaussian diffusion and removal of the least dense tenth."""
    n = len(points)
    d, ids = cKDTree(points).query(points, k=NEIGHBORS + 1)
    if not np.array_equal(ids[:, 0], np.arange(n)) or np.any(d[:, -1] <= 0):
        raise ValueError("Expected distinct observations")
    radius = d[:, -1]
    weights = np.exp(-0.5 * (d[:, 1:] / radius[:, None]) ** 2)
    weights /= weights.sum(axis=1, keepdims=True)
    average = np.einsum("ij,ijk->ik", weights, points[ids[:, 1:]])
    keep = np.sort(np.argsort(radius, kind="stable")[: n - n // 10])
    return {
        "original": (np.arange(n), points),
        "diffusion": (np.arange(n), (points + average) * 0.5),
        "density": (keep, points[keep]),
    }


def run():
    path = DIRECTORY / "cycle.npz"
    meta = json.loads((DIRECTORY / "examples.json").read_text())["examples"]["cycle"]
    if meta["key"] != "circle_19001" or meta["layer"] != "S" or sha256(path) != meta["sha256"]:
        raise ValueError("Wrong input for the single example")
    with np.load(path) as src:
        variants3d = variants(src["ef"])
        baseline = src["ef_phase"]
    output = {}
    for name, (rows, xyz) in variants3d.items():
        print("Fitting", name, len(rows), flush=True)
        fit = chunter(xyz)
        if name == "original":
            np.testing.assert_allclose(np.exp(1j * baseline), np.exp(1j * fit["phase"]), rtol=0, atol=1e-6)
        output.update({f"{name}_{k}": v for k, v in dict(**fit, xyz=xyz, rows=rows).items()})
    with np.load(path) as src:
        true = src["true"]
        output.update(row_id=src["row_id"], true=true)
    records = {}
    for name, (rows, xyz) in variants3d.items():
        phase = output[name + "_phase"]
        life = output[name + "_lifetimes"]
        diameter = float(pdist(xyz).max())
        records[name] = {
            "cells": len(rows),
            "top": float(life[0]),
            "second": float(life[1]),
            "diameter": diameter,
            "top_over_diameter": float(life[0]) / diameter,
            "top_over_second": float(life[0] / life[1]),
            "native": circular_agreement(phase, true[rows], ranks=False),
            "rank": circular_agreement(phase, true[rows]),
            "matched_original_native": circular_agreement(baseline[rows], true[rows], ranks=False),
            "matched_original_rank": circular_agreement(baseline[rows], true[rows]),
            "arc90_deg": arc90(phase),
            "original_arc90_deg": arc90(baseline[rows]),
        }
        print(name, records[name], flush=True)
    out = DIRECTORY / "one_example.npz"
    save_npz(out, **output)
    write_json(
        out.with_suffix(".json"), {"input_sha256": sha256(path), "output_sha256": sha256(out), "results": records}
    )


def diffusion_coordinates(*, from_pcs=False):
    """One random-walk step, using either expression or the first three PC scores as input."""
    path = DIRECTORY / "cycle.npz"
    meta = json.loads((DIRECTORY / "examples.json").read_text())["examples"]["cycle"]
    if meta["key"] != "circle_19001" or meta["layer"] != "S" or sha256(path) != meta["sha256"]:
        raise ValueError("Unexpected source")
    mu = np.array(meta["eigenvalues"][1:4])
    with np.load(path) as src:
        if from_pcs:
            from .embedding import spectral

            ef, graph = spectral(src["pca"])
            mu = np.array(graph["eigenvalues"][1:4])
        else:
            ef = src["ef"]
        # EF = D^(-1/2) U (1-mu) / sqrt(mu). Remove only its last factor.
        xyz = ef * np.sqrt(mu)
    fit = chunter(xyz)
    with np.load(path) as src:
        true = src["true"]
        ids = src["row_id"]
    out = DIRECTORY / ("pc_diffusion.npz" if from_pcs else "diffusion_map.npz")
    save_npz(out, **fit, xyz=xyz, true=true, row_id=ids)
    phase, life = fit["phase"], fit["lifetimes"]
    diameter = float(pdist(xyz).max())
    record = {
        "cells": len(xyz),
        "top": float(life[0]),
        "second": float(life[1]),
        "diameter": diameter,
        "top_over_diameter": float(life[0]) / diameter,
        "top_over_second": float(life[0] / life[1]),
        "native": circular_agreement(phase, true, ranks=False),
        "rank": circular_agreement(phase, true),
        "arc90_deg": arc90(phase),
    }
    print("map", record, flush=True)
    write_json(
        out.with_suffix(".json"),
        {"input_sha256": sha256(path), "output_sha256": sha256(out), "mu": mu.tolist(), "results": record},
    )


if __name__ == "__main__":
    run()
    diffusion_coordinates()
    diffusion_coordinates(from_pcs=True)
