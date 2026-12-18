"""Validate all saved inputs, angular diagnostics and H1 records before summarizing."""

import json
from functools import lru_cache

import numpy as np

from .. import simulate
from ..embedding import arc90
from ..phase_metrics import circular_agreement, harmonic_gain, rank_phase
from ..projection import polar
from ..statistics import diameter_score
from ..storage import INPUTS, ROOT, sha256
from . import confirmation, fresh, replication, ring
from .data import CHECK, DEVELOP, checksum, counts, gradient, truth
from .fit import measure
from .gallery import read
from .generate import CALIBRATION, DEST, EVALUATION
from .jobs import DIFFUSION, FIRST3, MEAN, PLANE, PRIMARY, STRONG
from .plan import scheduled


def require(ok, message):
    if not ok:
        raise ValueError(message)


def split(seed):
    if seed == DEVELOP:
        return "development"
    if seed in CHECK:
        return "internal"
    if seed in CALIBRATION:
        return "calibration"
    if seed in EVALUATION:
        return "evaluation"
    if seed in fresh.DRAWS:
        return "confirmation"
    raise ValueError(seed)


@lru_cache(maxsize=8)
def verify_input(seed):
    folder = fresh.ARCHIVE if seed in fresh.DRAWS else DEST
    path = folder / f"{seed}.npz"
    entry = json.loads(path.with_suffix(".json").read_text())
    require(
        entry
        == {
            "sha256": sha256(path),
            "seed": seed,
            "source": sha256(ROOT / "examples/Synthetic/lederer_utils.py"),
            "generator": sha256(simulate.__file__),
        },
        path,
    )
    return entry["sha256"]


def angular(phase, target, grad=None):
    require(phase.shape == target.shape and np.isfinite(phase).all(), "Misaligned phase")
    out = {
        "native": circular_agreement(phase, target, ranks=False),
        "rank": circular_agreement(phase, target),
        "arc90": arc90(phase),
    }
    if grad is not None:
        out["leakage"] = harmonic_gain(rank_phase(phase), *grad)
        out["leakage_native"] = harmonic_gain(phase, *grad)
    return out


@lru_cache(maxsize=6)
def matrix_digest(seed, panel, genes):
    return checksum(counts(seed, panel)[:, :genes])


def large_records(*, partitions=None):
    seen = set()
    for seed, panel, method in sorted(scheduled()):
        group = split(seed)
        if partitions is not None and group not in partitions:
            continue
        require((seed, panel, method) not in seen, "Duplicated scheduled fit")
        seen.add((seed, panel, method))
        if seed > 20000:
            verify_input(seed)
        a, r = read(seed, method, panel)
        n = 300 if panel == "mixed" or method.startswith("global_") else 150
        require(
            r["genes"] == n and r["index"] == 0 and r["source"] == matrix_digest(seed, panel, n),
            str((seed, panel, method)),
        )
        x, p = a["xyz"], a["phase"]
        require(x.shape[0] == len(p) == 3000 and np.isfinite(x).all() and np.isfinite(p).all(), "Invalid fit")
        if method == FIRST3:
            from .variants import matched_scale

            full = read(seed, DIFFUSION, panel)[0]["xyz"]
            np.testing.assert_allclose(x, matched_scale(full[:, :3], full), atol=1e-12, rtol=1e-12)
        is_polar = method.startswith("polar_")
        base = {"split": group, "cells": 3000, "seed": seed, "panel": panel, "genes": n}
        fields = measure(a) if not is_polar else {}
        if is_polar:
            np.testing.assert_array_equal(polar(x), p)
        else:
            require(a["support"].shape == (3000,) and a["support"].min() >= 1, "Invalid component sizes")
            require(np.isfinite(a["h1"]).all() and (a["h1"][:, 1] > a["h1"][:, 0]).all(), "Invalid lifetimes")
        if panel in ("cycle", "mixed"):
            ref = truth(seed)
            gradient_data = gradient(seed) if panel == "mixed" else None
            fields.update(angular(p, ref, gradient_data))
        for k, v in fields.items():
            if v is None:
                require(r[k] is None, k)
            else:
                np.testing.assert_allclose(r[k], v, atol=1e-10, rtol=1e-10, err_msg=f"{seed} {panel} {method} {k}")
        engine = "polar" if is_polar else a["engine"].item() if "engine" in a else "ripser"
        yield {**base, "method": method, "engine": engine, "dimensions": 2 if is_polar else x.shape[1], **fields}
        if panel in ("cycle", "mixed") and method in (DIFFUSION, PRIMARY, STRONG, MEAN, PLANE):
            yield {
                **base,
                "method": "polar_" + method,
                "engine": "polar",
                "dimensions": 2,
                **angular(polar(x), ref, gradient_data),
            }


def verify_scores(archive, n):
    """Reconstruct every score from the concatenated raw persistence endpoints."""
    h = archive["h1"].astype(float)
    values = archive["scores"]
    ds = archive["diameters"]
    offsets = archive["offsets"]
    require(values.shape == ds.shape == (n,) and offsets.shape == (n + 1,), "Wrong simulation count")
    require(offsets[0] == 0 and offsets[-1] == len(h) and np.all(np.diff(offsets) >= 0), "Invalid pointers")
    require(h.shape == (len(h), 2) and np.isfinite(h).all() and np.all(h[:, 1] > h[:, 0]), "Invalid diagrams")
    lengths = h[:, 1] - h[:, 0]
    recovered = [diameter_score(lengths[a:b], d) for a, b, d in zip(offsets[:-1], offsets[1:], ds)]
    np.testing.assert_array_equal(values, recovered)
    return values, h[: offsets[1]]


def small_records():
    for seed in ring.SEEDS:
        for key, panel in zip(ring.CONDITIONS, replication.ORDER):
            name = f"{key}_{seed}"
            path = INPUTS / f"{name}.npz"
            archived_stream, old = ring.baseline(name)
            with np.load(path) as src:
                cells, genes = src["S"].shape
            require((cells, genes) == (600, 300 if panel == "mixed" else 150), "Missing input")
            for method in ring.METHODS:
                file = ring.FOLDER / f"{name}_{method}.npz"
                with np.load(file) as a:
                    require(
                        (a["name"].item(), a["method"].item(), a["seed"].item(), a["source"].item())
                        == (name, method, archived_stream, sha256(path)),
                        file,
                    )
                    scores, _ = verify_scores(a, ring.N + 1)
                    if method == "base":
                        require(ring.pvalue(scores) == ring.pvalue(old), file)
                        # The two diameter kernels can differ at machine precision.
                        np.testing.assert_allclose(scores, old, atol=1e-12, rtol=1e-12)
                    require(a["xyz"].shape == (cells, 24 if method == ring.METHODS[2] else 3), file)
                yield (
                    {
                        "split": "reanalysis",
                        "cells": cells,
                        "seed": seed,
                        "panel": panel,
                        "genes": genes,
                        "method": method,
                    },
                    scores,
                )


def replicate_records(*, controls=False):
    for seed in CALIBRATION + EVALUATION if controls else EVALUATION:
        for kind in ("gradient_noise", "noise300") if controls else replication.ORDER:
            path = replication.FOLDER / f"{kind}_{seed}.npz"
            genes = 300 if kind in ("mixed", "gradient_noise", "noise300") else 150
            digest = checksum(replication.mixed_negative(seed, kind)) if controls else matrix_digest(seed, kind, genes)
            with np.load(path) as a:
                require(
                    (
                        a["kind"].item(),
                        a["method"].item(),
                        a["seed"].item(),
                        a["source"].item(),
                        a["generator_archive"].item(),
                    )
                    == (kind, DIFFUSION, seed, digest, verify_input(seed)),
                    path,
                )
                stream = [47186, seed] if controls else [49203, seed, replication.ORDER.index(kind)]
                np.testing.assert_array_equal(a["stream"], stream)
                scores, obs = verify_scores(a, 1 if controls else ring.N + 1)
                if not controls:
                    fit, meta = read(seed, DIFFUSION, kind)
                    np.testing.assert_allclose(fit["xyz"], a["xyz"], atol=1e-12, rtol=1e-12)
                    np.testing.assert_array_equal(fit["h1"][np.lexsort(fit["h1"].T)], obs)
                    np.testing.assert_allclose(scores[0], meta["ring"], rtol=1e-10, atol=1e-12)
            yield (
                {"split": split(seed), "cells": 3000, "seed": seed, "panel": kind, "genes": genes, "method": DIFFUSION},
                scores,
            )


def fresh_records(*, phase=False):
    for seed in fresh.DRAWS:
        with np.load(fresh.ARCHIVE / f"{seed}.npz") as src:
            for panel in ("cycle", "mixed") if phase else fresh.PANELS:
                x = src[panel]
                digest = checksum(x)
                require(x.shape == (600, 300 if panel in ("mixed", "gradient_noise") else 150), "Changed panel width")
                for method in confirmation.METHODS:
                    base = {
                        "split": "confirmation",
                        "cells": 600,
                        "seed": seed,
                        "panel": panel,
                        "genes": x.shape[1],
                        "method": method,
                    }
                    file = confirmation.path_for(seed, panel, method)
                    with np.load(file) as a:
                        require(
                            (
                                a["kind"].item(),
                                a["method"].item(),
                                a["seed"].item(),
                                a["source"].item(),
                                a["generator_archive"].item(),
                            )
                            == (panel, method, seed, digest, verify_input(seed)),
                            file,
                        )
                        np.testing.assert_array_equal(a["stream"], [84231, seed, fresh.PANELS.index(panel)])
                        if not phase:
                            scores, _ = verify_scores(a, ring.N + 1)
                            yield base, scores
                            continue
                        with np.load(confirmation.ANGLES / file.name) as fitted:
                            require(fitted["source"].item() == sha256(file), file)
                            grad = (src["gradient"], src["folds"]) if panel == "mixed" else None
                            yield {
                                **base,
                                "method": "polar_" + method,
                                "engine": "polar",
                                "dimensions": 2,
                                **angular(polar(a["xyz"]), src["true"].astype(float), grad),
                            }
                            if fitted["status"].item() != "ok":
                                yield {**base, "engine": fitted["status"].item()}
                                continue
                            values = angular(fitted["phase"], src["true"].astype(float), grad)
                            support = fitted["support"]
                            yield {
                                **base,
                                "engine": "ripser",
                                "dimensions": a["xyz"].shape[1],
                                **values,
                                "support": support.max() / 600,
                                "isolated": int((support == 1).sum()),
                                "ring": a["scores"][0],
                            }
