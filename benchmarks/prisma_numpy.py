"""Independent implementation sensitivity using the authors' unmodified CPU solver."""

import argparse
import json
import platform
import resource
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from importlib import metadata

import numba
import numpy as np

from .fitters import expression
from .phase_metrics import order_to_phase
from .run import HDF, MOUSE, REDUCED, tasks
from .storage import FITS, HERE, INPUTS, ROOT, save_npz, sha256, write_json

PANELS = REDUCED + HDF + MOUSE
NAME = "scprisma_numpy"


@numba.njit
def seed_numba(seed):
    np.random.seed(seed)


@numba.njit(parallel=True)
def seed_workers(seed):
    for i in numba.prange(numba.get_num_threads()):
        np.random.seed(seed + i)


def fit_numpy(S, depth, seed):
    from scPrisma.algorithms import reconstruction_cyclic

    # The upstream solver draws minibatches inside a parallel njit function.
    # Numba's worker and host RNG states are separate from NumPy's.
    numba.set_num_threads(1)
    np.random.seed(seed)
    seed_numba(seed)
    seed_workers(seed)
    soft, hard = reconstruction_cyclic(expression(S, depth), iterNum=100, optimize_alpha=True, verbose=False)
    if soft.shape != (len(S), len(S)) or not np.isfinite(soft).all() or soft.shape != hard.shape:
        raise ValueError("Bad soft assignment matrix")
    if not np.isin(hard, [0, 1]).all() or not (hard.sum(0) == 1).all() or not (hard.sum(1) == 1).all():
        raise ValueError("Bad permutation")
    order = np.argmax(hard, axis=1)
    return {
        "order": order,
        "phase": order_to_phase(order),
        "row_error": np.max(np.abs(soft.sum(1) - 1)),
        "column_error": np.max(np.abs(soft.sum(0) - 1)),
        "soft_sd": soft.std(),
        "assigned_mass": soft[np.arange(len(S)), order].mean(),
    }


def source_hashes():
    paths = [HERE / f"{n}.py" for n in ("fitters", "phase_metrics", "run", "storage", "prisma_numpy")]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def run(key):
    if (INPUTS / f"{key}.skip.json").exists():
        print("No defined reference", key)
        return
    features = INPUTS / f"{key}.npz"
    out = FITS / key / f"{NAME}.npz"
    record = out.with_suffix(".json")
    seed = 500000 + int(key.rsplit("_", 1)[1])
    info = {
        "task": key,
        "method": NAME,
        "seed": seed,
        "inputs": sha256(features),
        "truth_sha": sha256(INPUTS / f"{key}.truth.npz"),
        "sources": source_hashes(),
    }
    if record.exists():
        prev = json.loads(record.read_text())
        if prev["status"] == "ok" and all(prev[k] == v for k, v in info.items()) and prev["output"] == sha256(out):
            print("Checkpoint", key, NAME, flush=True)
            return "ok"
        raise RuntimeError(f"Check previous {record.name} for {key} before rerunning")
    info.update(
        python=platform.python_version(),
        platform=f"{platform.system()}-{platform.machine()}",
        versions={k: metadata.version(k) for k in ("scPrisma", "numpy", "scipy", "numba", "scikit-learn")},
        start_utc=datetime.now(timezone.utc).isoformat(),
    )
    print("START", key, NAME, info["start_utc"], flush=True)
    start = time.monotonic()
    with np.load(features) as data:
        S, depth = data["S"], data["depth"]
    info["cells"], info["genes"] = S.shape
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        try:
            values = fit_numpy(S, depth, seed)
            if not all(np.isfinite(z).all() for z in values.values()):
                raise ValueError("Nonfinite output")
            save_npz(out, **values)
            info.update(status="ok", output=sha256(out))
        except Exception:  # noqa: BLE001 - audit every failed fit, exit nonzero at the end
            info.update(status="failed", traceback=traceback.format_exc())
            print(info["traceback"], file=sys.stderr, flush=True)
    info["warnings"] = sorted({f"{w.category.__name__} {w.message}" for w in caught})
    info["worker_high_water_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024), 2
    )
    info["seconds"] = round(time.monotonic() - start, 4)
    write_json(record, info)
    print("END", key, NAME, info["status"], f"{info['seconds']}s", flush=True)
    return info["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", choices=PANELS, default=PANELS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=20)
    parser.add_argument("--stride", type=int, default=1)
    options = parser.parse_args()
    failures = 0
    for i in range(options.start, options.stop, options.stride):
        for panel in options.groups:
            if i < len(tasks(panel)):
                failures += int(run(tasks(panel)[i]) == "failed")
    if failures:
        sys.exit(f"{failures} fits failed")
