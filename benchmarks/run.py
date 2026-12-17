"""Run selected fits from frozen, blinded input files with atomic checkpoints."""

import argparse
import gc
import importlib.metadata
import platform
import resource
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone

import numpy as np

from . import fitters
from .storage import FITS, HERE, INPUTS, ROOT, save_npz, sha256, write_json

CORE = ("chunter", "pca", "velocycle", "scprisma")
LARGE = ("circle", "mixed")
REDUCED = ("circle_small", "mixed_small", "arc", "shuffle", "switch")
HDF = ("cap", "cap_large")
MOUSE = ("prostate", "prostate_legacy")
GROUPS = LARGE + REDUCED + HDF + MOUSE


def tasks(group):
    if group in LARGE + REDUCED:
        start = 29001 if group == "switch" else 19001
        seeds = range(start, start + 20)
    elif group in HDF:
        seeds = range(39001, 39006)
    elif group in MOUSE:
        seeds = range(49001, 49021)
    else:
        raise ValueError(group)
    return [f"{group}_{seed}" for seed in seeds]


def methods(group):
    result = [*CORE, "chunter2"]
    if group in LARGE:
        result.extend(["velocycle200", "chunter_su", "pca_su"])
    if group in REDUCED + HDF + MOUSE:
        result.append("scprisma300")
    if group == "mixed_small":
        result.append("scprisma_filter")
    if group in MOUSE:
        result.append("dpt")
    if group == "cap":
        result.extend(["velocycle_s", "velocycle_total"])
    return result


def dispatch(method, data, seed, rotate_prior, key):
    S, depth = data["S"], data["depth"]
    if method.startswith("velocycle"):
        paired = "U" in data and method not in ("velocycle_s", "velocycle_total")
        if method == "velocycle_total":
            S = S + data["U"]
            depth = data["depth"] + data["udepth"]
        return fitters.velocycle(
            S,
            depth,
            data["prior"],
            seed,
            steps=200 if method == "velocycle200" else 5000,
            U=data["U"] if paired else None,
            rotate_prior=rotate_prior,
        )
    if method == "scprisma_filter":
        with np.load(FITS / key / "scprisma.npz") as model:
            filtered = fitters.scprisma_filter(S, depth, model["order"])
        return {"filtered": filtered}
    if method in ("scprisma", "scprisma300"):
        longer = method == "scprisma300"
        return fitters.scprisma(S, depth, seed, steps=300 if longer else 100, optimize_alpha=longer)
    if method == "dpt":
        return {"linear": fitters.linear_dpt(S, depth, seed)}
    if method.endswith("_su"):
        S = np.column_stack([S, data["U"]])
        S = S[:, (S > 0).sum(0) >= 3]
        depth = S.sum(1)
    pcs = fitters.principal_components(fitters.expression(S, depth))
    if method in ("pca", "pca_su"):
        return {"phase": np.arctan2(pcs[:, 1], pcs[:, 0]), "linear": pcs[:, 0]}
    if method in ("chunter", "chunter2", "chunter_su"):
        return fitters.chunter(pcs[:, :2] if method == "chunter2" else pcs)
    raise ValueError(method)


def fit(key, method, *, refit=False):
    import json

    group, number = key.rsplit("_", 1)
    if method not in methods(group) or key not in tasks(group):
        raise ValueError(f"Unexpected fit {key} / {method}")
    features = INPUTS / (key + ".npz")
    if (INPUTS / f"{key}.skip.json").exists():
        print("No defined reference", key)
        return
    seed = 500000 + int(number)
    outdir = FITS / key
    report, output = outdir / f"{method}.json", outdir / f"{method}.npz"
    sources = [HERE / f"{name}.py" for name in ("fitters", "phase_metrics", "run", "storage")]
    sources.append(ROOT / "src/chunter/chunter.py")
    fingerprints = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    inputs = sha256(features)
    if report.exists() and output.exists() and not refit:
        old = json.loads(report.read_text())
        if (
            old["status"] == "ok"
            and old["inputs"] == inputs
            and old["output"] == sha256(output)
            and old["truth_sha"] == sha256(INPUTS / f"{key}.truth.npz")
            and old["sources"] == fingerprints
        ):
            print(f"Checkpoint {key} {method}", flush=True)
            return
        raise RuntimeError(f"Stale checkpoint for {key} {method}. Inspect before using --refit")
    start = time.monotonic()
    meta = {
        "task": key,
        "method": method,
        "seed": seed,
        "inputs": inputs,
        "sources": fingerprints,
        "truth_sha": sha256(INPUTS / f"{key}.truth.npz"),
        "start_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.system() + "-" + platform.machine(),
        "python": platform.python_version(),
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("velocycle", "scPrisma", "pyro-ppl", "numpy", "scipy", "torch", "scanpy", "ripser", "chunter")
        },
    }
    if method == "scprisma_filter":
        meta["ordering_sha"] = sha256(outdir / "scprisma.npz")
    print(f"START {key} {method} {meta['start_utc']}", flush=True)
    with np.load(features) as f:
        data = dict(f)
    meta["cells"], meta["genes"] = data["S"].shape
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        try:
            results = dispatch(method, data, seed, group in HDF, key)
            if any(not np.isfinite(z).all() for z in results.values()):
                raise ValueError("Non-finite model output")
            for field in ("phase", "linear"):
                if field in results and results[field].shape != (meta["cells"],):
                    raise ValueError(f"Incorrect {field} output shape")
            save_npz(output, **results)
            meta.update(status="ok", output=sha256(output))
        except Exception:  # noqa: BLE001 - preserve failures in a batch and return nonzero
            meta.update(status="failed", traceback=traceback.format_exc())
            print(meta["traceback"], file=sys.stderr, flush=True)
    meta["warnings"] = sorted({f"{w.category.__name__} {w.message}" for w in caught})
    meta["seconds"] = round(time.monotonic() - start, 4)
    meta["worker_high_water_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024), 2
    )
    write_json(report, meta)
    print(f"END {key} {method} {meta['status']} {meta['seconds']}s", flush=True)
    gc.collect()
    return meta["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--methods", nargs="+", help="Intersect these with each group's planned methods")
    parser.add_argument("--start", type=int, default=0, help="Zero-based index into each group")
    parser.add_argument("--stop", type=int, default=None, help="Exclusive end index into each group")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    failed = 0
    for index in range(args.start, args.stop or 20, args.stride):
        for group in args.groups:
            if index >= len(tasks(group)):
                continue
            for method in methods(group):
                if args.methods is None or method in args.methods:
                    status = fit(tasks(group)[index], method, refit=args.refit)
                    failed += int(status == "failed")
    if failed:
        sys.exit(f"{failed} fits failed")
