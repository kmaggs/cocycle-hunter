"""Single mixed example, holding PC and diffusion spaces fixed across angle estimators."""

import json

import numpy as np

from .embedding import DIRECTORY, arc90, spectral
from .fitters import chunter, expression, principal_components
from .projection import polar
from .storage import INPUTS, save_npz, sha256, write_json
from .synthetic_scores import scores


def half_features(spec):
    original = INPUTS / "mixed_19001.npz"
    if sha256(original) != spec["input_sha256"]:
        raise ValueError("Unexpected counts")
    with np.load(INPUTS / "mixed_19001.truth.npz") as full, np.load(INPUTS / "mixed_small_19001.truth.npz") as subset:
        genes = subset["genes"]
        positions = {g: i for i, g in enumerate(full["genes"])}
        columns = np.array([positions[g] for g in genes])
        np.testing.assert_array_equal(subset["ids"], full["ids"][:600])
    with (
        np.load(original) as large,
        np.load(INPUTS / "mixed_small_19001.npz") as small,
        np.load(DIRECTORY / "half_panel.npz") as isolated,
    ):
        x = large["S"][:, columns].copy()
        np.testing.assert_array_equal(x[:600], small["S"])
        np.testing.assert_array_equal(sorted(genes[np.char.startswith(genes, "C")]), sorted(isolated["genes"]))
    if x.shape != (3000, 300) or np.char.startswith(genes, "A").sum() != 150 or (x.sum(1) <= 0).any():
        raise ValueError("Wrong paired panel")
    return x, genes


def run(half=False):
    path = DIRECTORY / "mixture.npz"
    spec = json.loads((DIRECTORY / "examples.json").read_text())["examples"]["mixture"]
    if sha256(path) != spec["sha256"] or spec["key"] != "mixed_19001" or spec["genes"] != 600 or spec["layer"] != "S":
        raise ValueError("Unexpected mixed draw")
    extra = {}
    if half:
        x, genes = half_features(spec)
        pcs = principal_components(expression(x, x.sum(1)))
        print("Fitting half-panel PCA", flush=True)
        first = chunter(pcs)
        fitted = first["phase"]
        extra.update(genes=genes, depth=x.sum(1), pca_lifetimes=first["lifetimes"])
    else:
        with np.load(path) as z:
            pcs = z["pca"]
            fitted = z["pca_phase"]
    ef, graph = spectral(pcs)
    diffusion = ef * np.sqrt(graph["eigenvalues"][1:4])
    out = {
        **extra,
        "pca_xyz": pcs,
        "pca_polar": polar(pcs),
        "pca_chunter": fitted,
        "pcmap_xyz": diffusion,
        "pcmap_polar": polar(diffusion),
    }
    fit = chunter(diffusion)
    out.update(pcmap_chunter=fit["phase"], pcmap_lifetimes=fit["lifetimes"])
    labels = INPUTS / "mixed_19001.truth.npz"
    if sha256(labels) != spec["labels_sha256"]:
        raise ValueError("Mismatched labels")
    with np.load(path) as z, np.load(DIRECTORY / "cycle.npz") as isolated, np.load(labels) as truth:
        for k in ("true", "row_id"):
            np.testing.assert_array_equal(z[k], isolated[k])
        np.testing.assert_array_equal(z["row_id"], truth["ids"].astype(int))
        np.testing.assert_array_equal(z["true"], truth["phase"])
        np.testing.assert_array_equal(z["gradient"], truth["arc"])
        out.update(row_id=z["row_id"], true=z["true"], gradient=z["gradient"], folds=truth["folds"])
        results = {}
        for geom in ("pca", "pcmap"):
            for m in ("polar", "chunter"):
                key = geom + "_" + m
                a = out[key]
                row, _ = scores("mixed", None, truth, a)
                results[key] = {**{k: float(v) for k, v in row.items()}, "arc90_deg": arc90(a)}
                print(key, results[key], flush=True)
    if any(not np.isfinite(a).all() for key, a in out.items() if key != "genes"):
        raise ValueError("Nonfinite array")
    if half and len(set(out["genes"])) != 300:
        raise ValueError("Nonunique gene names")
    output = DIRECTORY / ("mixed_half.npz" if half else "mixed_projection.npz")
    save_npz(output, **out)
    write_json(
        output.with_suffix(".json"),
        {
            "input_sha256": sha256(path),
            "output_sha256": sha256(output),
            "labels_sha256": sha256(labels),
            "counts_sha256": spec["input_sha256"],
            "genes_per_process": 150 if half else 300,
            "graph": graph,
            "results": results,
        },
    )


if __name__ == "__main__":
    run()
    run(half=True)
