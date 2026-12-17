"""Post-hoc diagnostic on complete panels, including two matched negative controls."""

import argparse
import hashlib
import time

import numpy as np

from .ring_nulls import N, scores_from_counts, sources
from .run import tasks
from .storage import FITS, HERE, INPUTS, WORK, save_npz, sha256

CONDITIONS = ("circle", "mixed", "arc_full", "shuffle_full")


def setup(key):
    group, label = key.rsplit("_", 1)
    if group not in CONDITIONS or f"circle_{label}" not in tasks("circle"):
        raise ValueError(key)
    seed = 110000 + int(label) + 1000 * CONDITIONS.index(group)
    parent = {"arc_full": "mixed", "shuffle_full": "circle"}.get(group, group) + "_" + label
    features = INPUTS / f"{parent}.npz"
    truth = INPUTS / f"{parent}.truth.npz"
    guard = {
        **sources(),
        "full_ring.py": sha256(HERE / "full_ring.py"),
        "features": sha256(features),
        "labels": sha256(truth),
        "seed": seed,
    }
    with np.load(features) as d:
        x = d["S"]
    existing = None
    if group == "arc_full":
        with np.load(truth) as t:
            x = x[:, np.char.startswith(t["genes"], "A")]
    elif group == "shuffle_full":
        x = np.random.default_rng([seed, 0]).permuted(x, axis=0)
    else:
        fit = FITS / parent / "chunter.npz"
        guard["fit"] = sha256(fit)
        with np.load(fit) as d:
            existing = d["lifetimes"]
    if len(x) != 3000 or x.shape[1] != (600 if group == "mixed" else 300):
        raise ValueError(f"Unexpected shape {key} {x.shape}")
    guard["matrix"] = hashlib.sha256(x.tobytes()).hexdigest()
    return x, existing, guard


def checkpoint(path, guard):
    with np.load(path) as d:
        if not all(d[k].item() == v for k, v in guard.items()):
            raise ValueError(f"Stale full-size diagnostic {path}")
        scores, cells = d["scores"], d["cells"]
    if not 0 < len(scores) <= N + 1 or not np.isfinite(scores).all() or cells.shape != scores.shape:
        raise ValueError(f"Invalid full-size diagnostic {path}")
    return scores, cells


def diagnostic(key):
    folder = WORK / "nulls_full"
    path = folder / f"{key}.npz"
    partial = folder / f"{key}.partial.npz"
    x, existing, guard = setup(key)
    if path.is_file():
        if len(checkpoint(path, guard)[0]) != N + 1:
            raise ValueError(f"Incomplete diagnostic {key}")
        return
    start = time.monotonic()
    history = []
    if partial.exists():
        history = list(zip(*checkpoint(partial, guard)))
    print("START", key, "at", len(history), flush=True)
    for i in range(len(history), N + 1):
        if i == 0:
            result = scores_from_counts(x, existing)
        else:
            rng = np.random.default_rng([guard["seed"], i])
            result = scores_from_counts(rng.permuted(x, axis=0))
        history.append(result)
        if len(history) % 5 == 0 or i == N:
            s, c = map(np.asarray, zip(*history))
            if not np.isfinite(s).all():
                raise ValueError(f"Invalid score for {key}")
            save_npz(partial, **guard, scores=s, cells=c)
            if len(history) % 25 == 0:
                print(key, len(history), round(time.monotonic() - start, 1), "s", flush=True)
    partial.replace(path)
    print("Checked", key, N, "permutations", flush=True)


def data(key):
    path = WORK / "nulls_full" / f"{key}.npz"
    _, _, guard = setup(key)
    result, cells = checkpoint(path, guard)
    if len(result) != N + 1:
        raise ValueError(f"Incomplete null data for {key}")
    obs, null = result[0], result[1:]
    return {
        "score": obs,
        "permutations": N,
        "null_mean": null.mean(),
        "null_95": np.quantile(null, 0.95),
        "p": (1 + int((null >= obs).sum())) / (len(null) + 1),
        "null_min_cells": int(cells[1:].min()),
        "sha256": sha256(path),
    }, null


if __name__ == "__main__":
    from filelock import FileLock, Timeout

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=20)
    args = parser.parse_args()
    output = WORK / "nulls_full"
    output.mkdir(exist_ok=True, parents=True)
    for idx in range(args.start, args.stop):
        for condition in CONDITIONS:
            name = f"{condition}_{19001 + idx}"
            if (output / f"{name}.npz").exists():
                continue
            try:
                with FileLock(str(output / f"{name}.lock"), timeout=0):
                    diagnostic(name)
            except Timeout:
                print("Other worker holds", name, flush=True)
