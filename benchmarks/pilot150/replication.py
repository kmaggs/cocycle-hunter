"""Independent matched permutation and width-matched mixed controls, using adjusted diffusion."""

import argparse
import time

import numpy as np
from filelock import FileLock, Timeout

from ..statistics import diameter_score
from ..storage import save_npz, sha256
from .data import BASE, checksum, counts
from .generate import CALIBRATION, DEST, EVALUATION
from .geometry import prepare
from .jobs import DIFFUSION
from .low_memory import diagram
from .ring import N, pvalue
from .ring import diagram as independent_diagram

ORDER = ("shuffle", "arc", "cycle", "mixed")
FOLDER = BASE / "replication"


def mixed_negative(seed, kind):
    with np.load(DEST / f"{seed}.npz") as src:
        cols = np.column_stack((src["cycle"], src["arc"]))
    # Reconstruct the generator's final column order without seeing either latent coordinate.
    rng = np.random.default_rng(seed + 100000)
    for n in (3000, 3000, 300, 300, 3000, 600):
        rng.permutation(n)
    order = rng.permutation(300)
    if seed in EVALUATION:
        with np.load(BASE / "labels" / f"{seed}.npz") as f:
            np.testing.assert_array_equal(f["order"], order)
        np.testing.assert_array_equal(counts(seed, "mixed"), cols[:, order])
    n = 150 if kind == "gradient_noise" else 300
    if kind not in ("gradient_noise", "noise300"):
        raise ValueError(kind)
    rng = np.random.default_rng([47186, seed])
    cols[:, :n] = rng.permuted(cols[:, :n], axis=0)
    return np.ascontiguousarray(cols[:, order])


def independent_trial(seed, kind, path):
    t = time.monotonic()
    if kind in ORDER:
        S = counts(seed, kind)
        stream = [49203, seed, ORDER.index(kind)]
        number = N
    else:
        S = mixed_negative(seed, kind)
        stream = [47186, seed]
        number = 0
    if S.shape != (3000, 150 if kind in ("shuffle", "arc", "cycle") else 300):
        raise ValueError("Wrong matrix")
    shuffler = np.random.default_rng(stream)
    ds = []
    hs = []
    scores = []
    for i in range(number + 1):
        x = S if i == 0 else shuffler.permuted(S, axis=0)
        xyz, d = prepare(x, DIFFUSION)
        if d is not None or not np.isfinite(xyz).all() or xyz.shape != (3000, 24):
            raise ValueError("Malformed diffusion coordinates")
        if i == 0:
            original = xyz
        h, diameter = diagram(xyz)
        if (number > 0 and i in (0, 1)) or (number == 0 and seed in (CALIBRATION[0], EVALUATION[0])):
            ref, scale = independent_diagram(xyz)
            np.testing.assert_array_equal(h, ref)
            if scale != diameter:
                raise ValueError("Different cloud scales")
        hs.append(h)
        ds.append(diameter)
        scores.append(diameter_score(h[:, 1] - h[:, 0], diameter))
    scores = np.array(scores)
    if number > 0:
        pvalue(scores)
    save_npz(
        path,
        h1=np.concatenate(hs).astype(np.float32),
        offsets=np.cumsum([0] + [len(h) for h in hs]),
        diameters=np.array(ds),
        scores=scores,
        stream=stream,
        source=checksum(S),
        xyz=original,
        generator_archive=sha256(DEST / f"{seed}.npz"),
        method=DIFFUSION,
        seed=seed,
        kind=kind,
    )
    print("Saved", seed, kind, len(scores), round(time.monotonic() - t, 2), flush=True)


def run(groups):
    FOLDER.mkdir(parents=True, exist_ok=True)
    for group in groups:
        tests = group == "permutations"
        for seed in EVALUATION if tests else CALIBRATION + EVALUATION:
            for kind in ORDER if tests else ("gradient_noise", "noise300"):
                path = FOLDER / f"{kind}_{seed}.npz"
                if path.exists():
                    continue
                try:
                    with FileLock(str(path.with_suffix(".lock")), timeout=0):
                        if not path.exists():
                            print("Processing", seed, kind, flush=True)
                            independent_trial(seed, kind, path)
                except Timeout:
                    continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", choices=["permutations", "controls"])
    run(parser.parse_args().groups)
