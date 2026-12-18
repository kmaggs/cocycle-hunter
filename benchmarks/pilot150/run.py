"""Run fixed settings on specified panels. Unchanged original benchmark files are only read."""

import argparse
import json
import time

import numpy as np

from ..phase_metrics import harmonic_gain, rank_phase
from ..storage import save_npz, sha256, write_json
from .data import BASE, DEVELOP, checksum, counts, gradient, truth
from .fit import fit, measure
from .geometry import prepare


def path_for(seed, condition, method, index=0):
    return BASE / "fits" / f"{condition}_{seed}_{index}" / (method + ".npz")


def task(seed, condition, method, index=0):
    src = counts(seed, condition, index)
    n = 300 if condition == "mixed" or method.startswith("global_") else 150
    if src.shape[1] < n or (condition == "mixed" and method.startswith("global_")):
        raise ValueError("Unexpected input width")
    matrix = src[:, :n].copy()
    path = path_for(seed, condition, method, index)
    meta = path.with_suffix(".json")
    start = time.monotonic()
    if meta.exists():
        record = json.loads(meta.read_text())
        if record["source"] != checksum(matrix) or sha256(path) != record["sha256"]:
            raise ValueError("Stale inputs or outputs")
    else:
        xyz, d = prepare(matrix, method)
        if len(xyz) != 3000 or not np.all(np.isfinite(xyz)):
            raise ValueError("Missing points")
        use_reduction = method == "gene_robustnb_normal_300_6" and condition in ("cycle", "mixed")
        out = fit(xyz, d, use_reduction=use_reduction)
        scores = measure(out, truth(seed) if condition in ("cycle", "mixed") else None)
        if condition == "mixed":
            grad, folds = gradient(seed)
            scores["leakage"] = harmonic_gain(rank_phase(out["phase"]), grad, folds)
            scores["leakage_native"] = harmonic_gain(out["phase"], grad, folds)
        save_npz(path, **out)
        record = dict(
            seed=seed,
            condition=condition,
            index=index,
            method=method,
            genes=n,
            engine=out["engine"].item(),
            source=checksum(matrix),
            sha256=sha256(path),
            seconds=round(time.monotonic() - start, 3),
            **scores,
        )
        write_json(meta, record)
    print(
        seed,
        condition,
        method,
        " ".join(
            k + "=" + str(round(record[k], 4))
            for k in ("native", "rank", "leakage", "arc90", "ratio", "ring", "support", "seconds")
            if record.get(k) is not None
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="+")
    parser.add_argument("--conditions", default=["cycle"], nargs="+")
    parser.add_argument("--first", default=DEVELOP, type=int)
    parser.add_argument("--last", type=int)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    for seed in range(args.first, (args.last or args.first) + 1):
        for condition in args.conditions:
            for method in args.methods:
                task(seed, condition, method, args.index)
