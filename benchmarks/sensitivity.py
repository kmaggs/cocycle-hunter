"""Additional prespecified geometries and the isolated VeloCycle dependency check."""

import argparse
import json
import platform
import resource
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np

from . import fitters
from .run import HDF, LARGE, dispatch, tasks
from .storage import FITS, HERE, INPUTS, ROOT, save_npz, sha256, write_json

GEOMETRY = "chunter2_su"
PINNED = "velocycle_pinned"
SUBSET = ("circle_small", "mixed_small", "switch", *HDF, *LARGE, "prostate")


def checks(key):
    group = key.rsplit("_", 1)[0]
    return [
        name
        for name, valid in [(GEOMETRY, group in LARGE), (PINNED, group in SUBSET and key == tasks(group)[0])]
        if valid
    ]


def source_hashes(method):
    paths = [HERE / f"{n}.py" for n in ("fitters", "phase_metrics", "run", "storage", "sensitivity")]
    if method == GEOMETRY:
        paths.append(ROOT / "src/chunter/chunter.py")
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def geometry(data):
    counts = np.column_stack([data["S"], data["U"]])
    counts = counts[:, (counts > 0).sum(0) >= 3]
    pcs = fitters.principal_components(fitters.expression(counts, counts.sum(1)))
    return fitters.chunter(pcs[:, :2])


def run(key, method):
    if method not in checks(key):
        raise ValueError("Unexpected sensitivity run")
    if (INPUTS / f"{key}.skip.json").exists():
        return
    group, label = key.rsplit("_", 1)
    seed = 500000 + int(label)
    features = INPUTS / f"{key}.npz"
    out = FITS / key / f"{method}.npz"
    record = out.with_suffix(".json")
    versions = {
        k: version(k) for k in ("numpy", "scipy", "scikit-learn", "anndata", "pandas", "torch", "pyro-ppl", "velocycle")
    }
    if method == PINNED:
        from importlib.metadata import requires

        from packaging.requirements import Requirement

        for raw in requires("velocycle"):
            req = Requirement(raw)
            if (not req.marker or req.marker.evaluate()) and version(req.name) not in req.specifier:
                raise ValueError(f"VeloCycle dependency mismatch for {req.name}")
    else:
        versions.update(chunter=version("chunter"), ripser=version("ripser"))
    info = {
        "task": key,
        "method": method,
        "seed": seed,
        "inputs": sha256(features),
        "truth_sha": sha256(INPUTS / f"{key}.truth.npz"),
        "sources": source_hashes(method),
        "versions": versions,
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
    }
    if record.exists():
        old = json.loads(record.read_text())
        if old["status"] == "ok" and all(old[k] == v for k, v in info.items()) and old["output"] == sha256(out):
            print("Checkpoint", key, method, flush=True)
            return "ok"
        raise RuntimeError(f"Inspect {record} before rerunning")
    info["start_utc"] = datetime.now(timezone.utc).isoformat()
    print("START", key, method, info["start_utc"], flush=True)
    start = time.monotonic()
    with np.load(features) as data:
        x = dict(data)
    info["cells"], info["genes"] = x["S"].shape
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        try:
            results = geometry(x) if method == GEOMETRY else dispatch("velocycle", x, seed, group in HDF, key)
            if not all(np.isfinite(z).all() for z in results.values()) or results["phase"].shape != (info["cells"],):
                raise ValueError("Invalid output")
            save_npz(out, **results)
            info.update(status="ok", output=sha256(out))
        except Exception:  # noqa: BLE001 - preserve individual failures for the audit
            info.update(status="failed", traceback=traceback.format_exc())
            print(info["traceback"], file=sys.stderr, flush=True)
    info["warnings"] = sorted({f"{w.category.__name__} {w.message}" for w in caught})
    info["worker_high_water_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024), 2
    )
    info["seconds"] = round(time.monotonic() - start, 4)
    write_json(record, info)
    print("END", key, method, info["status"], f"{info['seconds']}s", flush=True)
    return info["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=(GEOMETRY, PINNED))
    parser.add_argument("--groups", choices=SUBSET, nargs="+")
    options = parser.parse_args()
    failures = 0
    for group in options.groups or SUBSET:
        for case in tasks(group):
            if options.method in checks(case):
                failures += int(run(case, options.method) == "failed")
    if failures:
        sys.exit(f"{failures} fits failed")
