"""Hold the Torch implementation and step count fixed, varying only alpha estimation."""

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

from .fitters import scprisma
from .run import GROUPS, tasks
from .storage import FITS, HERE, INPUTS, ROOT, save_npz, sha256, write_json

NAME = "scprisma_alpha"


def source_hashes():
    paths = [HERE / f"{k}.py" for k in ("fitters", "phase_metrics", "prisma_spectrum", "run", "storage")]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def matched_fit(key):
    if (INPUTS / f"{key}.skip.json").exists():
        return
    path = INPUTS / f"{key}.npz"
    result = FITS / key / f"{NAME}.npz"
    record = result.with_suffix(".json")
    seed = 500000 + int(key.rsplit("_", 1)[1])
    info = {
        "task": key,
        "method": NAME,
        "seed": seed,
        "sources": source_hashes(),
        "inputs": sha256(path),
        "truth_sha": sha256(INPUTS / f"{key}.truth.npz"),
        "versions": {p: version(p) for p in ("scPrisma", "numpy", "numba", "scipy", "torch", "scikit-learn")},
        "python": platform.python_version(),
        "platform": platform.system() + "-" + platform.machine(),
    }
    if record.exists():
        previous = json.loads(record.read_text())
        if (
            previous["status"] == "ok"
            and all(previous[k] == v for k, v in info.items())
            and previous["output"] == sha256(result)
        ):
            print("Checkpoint", key, NAME, flush=True)
            return "ok"
        raise RuntimeError(f"Inspect previous result for {key} before continuing")
    info["start_utc"] = datetime.now(timezone.utc).isoformat()
    print("START", key, NAME, info["start_utc"], flush=True)
    start = time.monotonic()
    with np.load(path) as data:
        counts, depth = data["S"], data["depth"]
    info["cells"], info["genes"] = counts.shape
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        try:
            output = scprisma(counts, depth, seed, steps=100, optimize_alpha=True)
            if not all(np.isfinite(v).all() for v in output.values()):
                raise ValueError("Invalid scPrisma results")
            save_npz(result, **output)
            info.update(status="ok", output=sha256(result))
        except Exception:  # noqa: BLE001 - report every failure and return a nonzero status at batch end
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
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=20)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()
    failed = 0
    for i in range(args.start, args.stop, args.stride):
        for group in args.groups:
            if i < len(tasks(group)):
                failed += int(matched_fit(tasks(group)[i]) == "failed")
    if failed:
        sys.exit(f"{failed} fits failed")
