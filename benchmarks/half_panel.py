"""Hold the cells fixed and halve the spliced RNA panel in draw 19001."""

import json

import numpy as np
from scipy.spatial.distance import pdist

from .embedding import DIRECTORY, arc90, spectral
from .fitters import chunter, expression, principal_components
from .phase_metrics import circular_agreement
from .storage import INPUTS, save_npz, sha256, write_json


def run():
    source = INPUTS / "circle_19001.npz"
    meta = json.loads((DIRECTORY / "examples.json").read_text())["examples"]["cycle"]
    if sha256(source) != meta["input_sha256"]:
        raise ValueError("Source mismatch")
    with np.load(source) as data, np.load(INPUTS / "circle_small_19001.npz") as small:
        s = data["S"][:, :150].copy()
        np.testing.assert_array_equal(s[:600], small["S"])
    if s.shape != (3000, 150) or (s.sum(1) <= 0).any() or ((s > 0).sum(0) < 3).any() or (np.ptp(s, axis=0) == 0).any():
        raise ValueError("Unexpected subset")
    x = expression(s, s.sum(1))
    pcs = principal_components(x)
    ef, graph = spectral(pcs)
    coord = ef * np.sqrt(graph["eigenvalues"][1:4])
    out = {"pca": pcs, "pcmap": coord, "depth": s.sum(1)}
    for k in ("pca", "pcmap"):
        print("Fitting", k, flush=True)
        fit = chunter(out[k])
        for f, v in fit.items():
            out[k + "_" + f] = v
            if not np.all(np.isfinite(v)):
                raise ValueError("Non-finite fit")
    truth = INPUTS / "circle_19001.truth.npz"
    if sha256(truth) != meta["labels_sha256"]:
        raise ValueError("Truth mismatch")
    with (
        np.load(truth) as data,
        np.load(DIRECTORY / "cycle.npz") as original,
        np.load(INPUTS / "circle_small_19001.truth.npz") as small,
    ):
        out["genes"] = data["genes"][:150]
        out["row_id"] = data["ids"].astype(int)
        out["true"] = t = data["phase"].astype(float)
        np.testing.assert_array_equal(out["genes"], small["genes"])
        for key in ["row_id", "true"]:
            np.testing.assert_array_equal(out[key], original[key])
    records = {}
    for k in ("pca", "pcmap"):
        v = out[k + "_lifetimes"]
        a = out[k + "_phase"]
        records[k] = {
            "native": circular_agreement(a, t, ranks=False),
            "rank": circular_agreement(a, t),
            "arc90_deg": arc90(a),
            "resultant": float(abs(np.exp(1j * a).mean())),
            "top_over_second": float(v[0] / v[1]),
            "top_over_diameter": float(v[0] / pdist(out[k]).max()),
        }
        print(k, records[k], flush=True)
    path = DIRECTORY / "half_panel.npz"
    save_npz(path, **out)
    write_json(
        path.with_suffix(".json"),
        {
            "input_sha256": sha256(source),
            "labels_sha256": sha256(truth),
            "output_sha256": sha256(path),
            "cells": s.shape[0],
            "genes": s.shape[1],
            "graph": graph,
            "results": records,
        },
    )


if __name__ == "__main__":
    run()
