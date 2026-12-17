"""Numerical check of three-PC cHunter and PCA using the locked macOS OpenBLAS builds."""

import argparse
import gzip
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import require, source_set
from .evaluate import write_csv
from .phase_metrics import circular_agreement
from .run import GROUPS, MOUSE, fit, tasks
from .storage import HERE, OUT, ROOT, WORK, save_npz, sha256, write_json

COHORTS = {"original": GROUPS, "luminal": MOUSE}
METHODS = ("chunter", "pca")
DEST = OUT / "backend"
CACHE = WORK / "backend"
REQUIREMENTS = HERE / "openblas-mac-requirements.txt"


def builds(alternative):
    """Inspect the loaded native extensions and loaded thread pools before fitting."""
    import scipy
    from numpy._core import _multiarray_umath
    from scipy.linalg import _fblas
    from threadpoolctl import threadpool_info

    details = {}
    lock = (ROOT / "uv.lock").read_text()
    for module, extension in [(np, _multiarray_umath), (scipy, _fblas)]:
        lib = module.__name__
        vendor = module.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"].lower()
        require(("openblas" if alternative else "accelerate") in vendor, lib + " BLAS vendor")
        require(module.__version__ == {"numpy": "2.2.5", "scipy": "1.15.2"}[lib], lib + " release")
        info = {"blas": vendor, "version": module.__version__, "extension_sha256": sha256(extension.__file__)}
        if alternative:
            direct = json.loads(metadata.distribution(lib).read_text("direct_url.json"))["url"]
            candidates = [s for s in REQUIREMENTS.read_text().splitlines() if s.startswith(direct + " ")]
            require(len(candidates) == 1, lib + " OpenBLAS build")
            digest = candidates[0].split("--hash=sha256:")[1]
            require(direct in lock and digest in lock and len(digest) == 64, lib + " wheel lock")
            info.update(wheel=Path(direct).name, wheel_sha256=digest)
        details[lib] = info
    limits = {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")}
    require(set(limits.values()) == {"2"}, "use the two-thread benchmark environment")
    pools = [
        {k: x[k] for k in ("internal_api", "num_threads", "version")}
        for x in threadpool_info()
        if x["user_api"] == "blas"
    ]
    if alternative:
        require(
            len(pools) == 2 and all(s["internal_api"] == "openblas" and s["num_threads"] == 2 for s in pools),
            "OpenBLAS thread pools",
        )
    return {"packages": details, "thread_limits": limits, "pools": pools}


def launch(start, stop):
    baseline = builds(False)
    for cohort in COHORTS:
        path = CACHE / cohort
        path.mkdir(parents=True, exist_ok=True)
        source = (WORK if cohort == "original" else WORK / cohort) / "inputs"
        target = path / "inputs"
        if not target.exists():
            target.symlink_to(source, target_is_directory=True)
        require(target.resolve() == source.resolve(), cohort + " input identity")
        env = {**os.environ, "CHUNTER_WORK": str(path), "PYTHONPATH": str(WORK / "openblas")}
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "benchmarks.backend",
                "worker",
                "--cohort",
                cohort,
                "--start",
                str(start),
                "--stop",
                str(stop),
            ],
            env=env,
            cwd=ROOT,
            check=True,
        )
    write_json(CACHE / "production.json", baseline)


def worker(cohort, start, stop):
    require(WORK.name == cohort and WORK.parent.name == "backend", "backend working directory")
    versions = builds(True)
    record = WORK / "alternative.json"
    if record.exists():
        require(json.loads(record.read_text()) == versions, "unchanged numerical libraries")
    else:
        write_json(record, versions)
    for index in range(start, stop):
        for group in COHORTS[cohort]:
            if index >= len(tasks(group)):
                continue
            key = tasks(group)[index]
            for method in METHODS:
                if fit(key, method) == "failed":
                    raise ValueError(f"Investigate {cohort} {key} {method} OpenBLAS fit")


def compare(original, alternate, lifetimes=None, other=None):
    """Use a single rotation and optional reflection to compare native cell angles."""
    require(original.shape == alternate.shape and np.isfinite(alternate).all(), "phase replay")
    delta = original[None, :] - np.array([1, -1])[:, None] * alternate[None, :]
    moments = np.exp(1j * delta).mean(axis=1)
    best = np.argmax(np.abs(moments))
    angle_errors = np.angle(np.exp(1j * (delta[best] - np.angle(moments[best]))))
    row = {
        "rank_agreement": circular_agreement(original, alternate),
        "native_agreement": np.abs(moments[best]),
        "max_error_rad": np.max(np.abs(angle_errors)),
        "rms_error_rad": np.sqrt((angle_errors**2).mean()),
        "r_original": abs(np.exp(1j * original).mean()),
        "r_openblas": abs(np.exp(1j * alternate).mean()),
    }
    if lifetimes is not None:
        for key, x in (("original", lifetimes), ("openblas", other)):
            require(len(x) and np.isfinite(x).all() and (np.diff(x) <= 0).all(), key + " H1 lifetimes")
            row["h1_n_" + key] = len(x)
            row["h1_top_" + key] = x[0]
            if len(x) > 1:
                row["h1_gap_" + key] = x[0] - x[1]
        row["h1_identical"] = np.array_equal(lifetimes, other)
    return row


def combinations():
    for cohort, groups in COHORTS.items():
        for group in groups:
            for key in tasks(group):
                for method in METHODS:
                    yield cohort, group, key, method


def collect():
    out, meta = {}, []
    versions = json.loads((CACHE / "production.json").read_text())
    require(versions == builds(False), "production library identity")
    alternatives = [json.loads((CACHE / group / "alternative.json").read_text()) for group in COHORTS]
    require(alternatives[0] == alternatives[1], "same OpenBLAS libraries")
    for cohort, _, key, method in combinations():
        path = CACHE / cohort / "fits" / key / method
        record = json.loads(path.with_suffix(".json").read_text())
        archive = path.with_suffix(".npz")
        require(record["status"] == "ok" and record["output"] == sha256(archive), str(path))
        meta.append({"cohort": cohort, **record})
        with np.load(archive) as values:
            for name in ("phase", "lifetimes"):
                if name in values:
                    out[f"{cohort}__{key}__{method}__{name}"] = values[name]
    write_json(DEST / "builds.json", {"production": versions, "alternative": alternatives[0]})
    save_npz(DEST / "estimates.npz", **out)
    raw = json.dumps(meta, sort_keys=True, allow_nan=False).replace(str(ROOT), ".").replace(str(Path.home()), "~")
    with gzip.GzipFile(str(DEST / "fit_records.json.gz"), "wb", mtime=0) as stream:
        stream.write(raw.encode())


def logs(folder):
    with gzip.open(folder / "fit_records.json.gz", "rt") as f:
        return json.load(f)


def verify(store=False):
    builds_used = json.loads((DEST / "builds.json").read_text())
    for package in ("numpy", "scipy"):
        a, b = [builds_used[k]["packages"][package] for k in ("production", "alternative")]
        require(a["version"] == b["version"] and "accelerate" in a["blas"] and "openblas" in b["blas"], "BLAS replay")
        require(
            b["wheel"] in REQUIREMENTS.read_text() and b["wheel_sha256"] in REQUIREMENTS.read_text(), "wheel digest"
        )
    records = logs(DEST)
    test = {(o["cohort"], o["task"], o["method"]): o for o in records}
    require(len(records) == len(test) == len(list(combinations())), "backend coverage")
    rows = []
    with ExitStack() as stack:
        archives = {}
        reports = {}
        for cohort, folder in [("original", OUT), ("luminal", OUT / "luminal")]:
            archives[cohort] = stack.enter_context(np.load(folder / "estimates.npz"))
            reports[cohort] = {(o["task"], o["method"]): o for o in logs(folder)}
        alt = stack.enter_context(np.load(DEST / "estimates.npz"))
        for cohort, group, key, method in combinations():
            obj, control = reports[cohort][key, method], test[cohort, key, method]
            require(obj["sources"] == control["sources"] == source_set(method), key + " identical algorithms")
            for field in ("seed", "inputs", "truth_sha", "cells", "genes", "platform", "python", "versions"):
                require(obj[field] == control[field], key + " " + field)
            require(obj["status"] == control["status"] == "ok", key + " valid outputs")
            name = f"{key}__{method}__"
            tag = f"{cohort}__{name}"
            old = archives[cohort]
            use_h1 = method == "chunter"
            metrics = compare(
                old[name + "phase"],
                alt[tag + "phase"],
                old[name + "lifetimes"] if use_h1 else None,
                alt[tag + "lifetimes"] if use_h1 else None,
            )
            rows.append(
                {
                    "cohort": cohort,
                    "panel": group,
                    "task": key,
                    "method": method,
                    "matmul_original": any("matmul" in w for w in obj["warnings"]),
                    "matmul_openblas": any("matmul" in w for w in control["warnings"]),
                    **metrics,
                }
            )
    frame = pd.DataFrame(rows)
    path = DEST / "comparison.csv"
    if store:
        write_csv(path, frame)
    pd.testing.assert_frame_equal(pd.read_csv(path), frame, check_exact=False, check_dtype=False, atol=1e-9, rtol=1e-7)
    print("Verified numerical checks", len(frame), "pairs")
    print(
        frame.groupby("method")
        .agg(
            {
                "rank_agreement": "min",
                "native_agreement": "min",
                "max_error_rad": "max",
                "matmul_original": "sum",
                "matmul_openblas": "sum",
            }
        )
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score", "verify", "worker"))
    parser.add_argument("--cohort", choices=tuple(COHORTS), help=argparse.SUPPRESS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=20)
    args = parser.parse_args()
    if args.action == "fit":
        launch(args.start, args.stop)
    elif args.action == "worker":
        worker(args.cohort, args.start, args.stop)
    else:
        if args.action == "score":
            collect()
        verify(store=args.action == "score")
