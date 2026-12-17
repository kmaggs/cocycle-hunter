"""Validate the campaign design, blinded inputs and checkpoint integrity before scoring."""

import argparse
import hashlib
import json
from collections import Counter
from functools import cache

import numpy as np

from . import prisma_numpy, prisma_spectrum, sensitivity
from .phase_metrics import circular_agreement, order_to_phase
from .run import GROUPS, HDF, LARGE, MOUSE, REDUCED, methods, tasks
from .statistics import phase_diagnostics
from .storage import FITS, HERE, INPUTS, ROOT, sha256


def expected(key):
    group = key.rsplit("_", 1)[0]
    runs = methods(group)
    if group in prisma_numpy.PANELS:
        runs.append(prisma_numpy.NAME)
    return [*runs, prisma_spectrum.NAME, *sensitivity.checks(key)]


@cache
def source_set(method):
    if method == prisma_spectrum.NAME:
        return prisma_spectrum.source_hashes()
    if method == prisma_numpy.NAME:
        return prisma_numpy.source_hashes()
    if method in (sensitivity.GEOMETRY, sensitivity.PINNED):
        return sensitivity.source_hashes(method)
    paths = [HERE / f"{k}.py" for k in ("fitters", "phase_metrics", "run", "storage")] + [
        ROOT / "src/chunter/chunter.py"
    ]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def require(condition, context):
    if not condition:
        raise ValueError(f"Verification failed for {context}")


def load_npz(path):
    with np.load(path, allow_pickle=False) as obj:
        return dict(obj)


def blinded(key):
    group = key.rsplit("_", 1)[0]
    path = INPUTS / f"{key}.npz"
    secret = INPUTS / f"{key}.truth.npz"
    data, truth = load_npz(path), load_npz(secret)
    fields = {"S", "depth", "prior"}
    if (group in LARGE + REDUCED and group != "switch") or group in HDF:
        fields.add("U")
    if group in HDF:
        fields.add("udepth")
    require(set(data) == fields, key + " feature whitelist")
    S = data["S"]
    n, g = S.shape
    require(n == len(truth["ids"]) == len(set(truth["ids"])), key + " cells")
    require(g == len(truth["genes"]) == len(set(truth["genes"])), key + " genes")
    require(set(truth["ids"]).isdisjoint(truth["excluded_ids"]), key + " excluded cells")
    require(set(truth["genes"]).isdisjoint(truth["excluded_genes"]), key + " excluded genes")
    require(
        data["prior"].shape == (g,) and data["prior"].dtype == bool and data["prior"].sum() >= 2, key + " PCA prior"
    )
    for field in ("S", "U"):
        if field in data:
            x = data[field]
            require(x.shape == (n, g) and x.dtype.kind in "iu" and x.min() >= 0, key + " " + field)
    for field in ("depth", "udepth"):
        if field in data:
            x = data[field]
            require(x.shape == (n,) and np.isfinite(x).all() and x.min() > 0, key + " " + field)
    require(np.all((S > 0).sum(0) >= 3) and np.all(np.ptp(S, axis=0) > 0) and np.all(S.sum(1) > 0), key + " shared QC")
    if group in LARGE + REDUCED:
        require(np.array_equal(data["depth"], S.sum(1)), key + " matrix depth")
        require(len(truth["phase"]) == n and np.isfinite(truth["phase"]).all(), key + " reference phase")
    if group in HDF:
        cfg = json.loads((INPUTS / "cap.json").read_text())
        panel = cfg["panels"][key]
        require(set(truth["genes"]).isdisjoint(panel["excluded"]), key + " held-out panel or alias")
        require(set(truth["genes"][data["prior"]]) == set(panel["training_prior"]), key + " marker prior")
        for layer in ("validation_s", "validation_u"):
            require(truth[layer].shape == (n, len(panel["validation"])), key + " " + layer)
        require(truth["orientation"].shape == (n, 8), key + " anchors")
    if group in MOUSE:
        require(n + len(truth["excluded_ids"]) == 1100, key + " denominator")
        require("U" not in data and data["prior"].all(), key + " single matrix")
        library = truth["library"]
        stage = truth["stage"]
        require(np.isin(library, [1, 2]).all() and np.isin(stage, np.arange(11)).all(), key + " labels")
        bins = np.bincount(2 * stage + library - 1, minlength=22)
        require(bins.min() > 0 and bins.max() <= 50, key + " balance")
        require(
            all(x.startswith(f"T{i:02d}_") and f"_{j}_id-" in x for x, i, j in zip(truth["ids"], stage, library)),
            key + " ID alignment",
        )
    return data, truth, {"inputs": sha256(path), "truth_sha": sha256(secret), "cells": n, "genes": g}


def read_fit(key, name, inputs):
    root = FITS / key
    record = root / f"{name}.json"
    obj = json.loads(record.read_text())
    seed = 500000 + int(key.rsplit("_", 1)[1])
    guard = {"seed": seed, "task": key, "method": name, "sources": source_set(name), **inputs}
    for k, v in guard.items():
        require(obj[k] == v, f"{key} {name} {k}")
    if name == "scprisma_filter":
        require(obj["ordering_sha"] == sha256(root / "scprisma.npz"), key + " filter parent checksum")
    path = record.with_suffix(".npz")
    if obj["status"] == "failed":
        require("traceback" in obj, key + " failure log")
        return obj, None
    require(obj["status"] == "ok" and sha256(path) == obj["output"], f"{key} {name} output checksum")
    result = load_npz(path)
    n = inputs["cells"]
    require(all(np.isfinite(x).all() for x in result.values()), f"{key} {name} finite")
    for field in ("phase", "initial", "linear"):
        if field in result:
            require(result[field].shape == (n,) and np.ptp(result[field]) > 0, f"{key} {name} {field}")
    if name == "scprisma_filter":
        require(result["filtered"].shape == (n, inputs["genes"]), key + " filtered shape")
    elif name == "dpt":
        require("linear" in result, key + " diffusion coordinate")
    else:
        require("phase" in result, f"{key} {name} missing angle")
    if name.startswith("velocycle"):
        steps = 200 if name == "velocycle200" else 5000
        require(result["losses"].shape == (steps,), key + " SVI length")
    if name.startswith("scprisma") and name != "scprisma_filter":
        require(np.array_equal(order_to_phase(result["order"]), result["phase"]), key + " permutation inverse")
    if name.startswith("chunter"):
        t = result["lifetimes"]
        require(t.ndim == 1 and len(t) > 0 and (np.diff(t) <= 0).all() and t[-1] >= 0, key + " H1 lifetimes")
    return obj, result


def diagnostics(obj, result):
    row = {
        k: obj[k]
        for k in ("task", "method", "seed", "cells", "genes", "status", "start_utc", "seconds", "worker_high_water_mib")
    }
    row.update(warnings=len(obj["warnings"]), matmul=any("matmul" in w for w in obj["warnings"]))
    if result is None:
        return row
    if "phase" in result:
        row.update(phase_diagnostics(result["phase"]))
    if "soft_sd" in result:
        for field in ("row_error", "column_error", "soft_sd", "assigned_mass"):
            row[field] = float(result[field])
        row["scaled_sd"] = row["soft_sd"] * obj["cells"]
        row["scaled_mass"] = row["assigned_mass"] * obj["cells"]
        row["near_uniform"] = row["scaled_sd"] < 0.001
        row["large_error"] = max(row["row_error"], row["column_error"]) > 0.1
    if "losses" in result:
        loss = result["losses"]
        m = len(loss) // 10
        row.update(
            steps=len(loss),
            loss_first_tenth=np.median(loss[:m]),
            loss_previous_tenth=np.median(loss[-2 * m : -m]),
            loss_last_tenth=np.median(loss[-m:]),
            prior_agreement=circular_agreement(result["phase"], result["initial"]),
        )
    return row


def identifier_hashes(ids):
    """Match shared rows across fits without publishing the original barcode strings."""
    return np.array([hashlib.sha256(x.encode()).hexdigest()[:24] for x in ids], dtype="S24")


def campaign(groups=GROUPS, partial=False):
    for group in groups:
        for key in tasks(group):
            if (INPUTS / f"{key}.skip.json").exists():
                require(group == "switch" and not (FITS / key).exists(), key + " skipped")
                yield group, key, None, None, {}, {}
                continue
            if not (INPUTS / f"{key}.npz").exists() and partial:
                continue
            data, truth, inputs = blinded(key)
            known = expected(key)
            require({p.stem for p in (FITS / key).glob("*.json")} <= set(known), key + " unexpected experiment")
            reports, fits = {}, {}
            for name in known:
                if partial and not (FITS / key / f"{name}.json").is_file():
                    continue
                reports[name], z = read_fit(key, name, inputs)
                if z is not None:
                    fits[name] = z
            yield group, key, data, truth, reports, fits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--progress", action="store_true", help="Verify currently available fits without writing results"
    )
    args = parser.parse_args()
    statuses = Counter()
    for _, key, data, _, reports, _ in campaign(partial=args.progress):
        if data is None:
            statuses["skipped"] += 1
        statuses.update(z["status"] for z in reports.values())
    print("Verified", dict(statuses), "out of", sum(len(expected(k)) for g in GROUPS for k in tasks(g)), "planned fits")
