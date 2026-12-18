"""Independent paired comparison on the same 600-cell geometry as the original table."""

import argparse
import time

import numpy as np
from filelock import FileLock, Timeout

from ..fitters import principal_components
from ..statistics import diameter_score
from ..storage import save_npz, sha256
from .data import BASE, checksum
from .fresh import ARCHIVE, DRAWS, PANELS
from .geometry import prepare
from .graphs import graph_embedding
from .local import move
from .low_memory import diagram
from .ring import METHODS as SCREEN
from .ring import N, pvalue
from .ring import diagram as independent_diagram
from .variants import gene_transform, matched_scale

STRONG = SCREEN[-1]
DIFFUSION = SCREEN[2]
ADJUST = "gene_robustnb"
MEAN = "gene_robustnb_mean_60_6"
METHODS = ("base", STRONG, ADJUST, MEAN, DIFFUSION)
FOLDER = BASE / "confirmation"
ANGLES = BASE / "confirmation_phases"


def geometries(a):
    """Reuse the two PC decompositions within a single permutation, never across permutations."""
    original, _ = prepare(a, "base")
    adjusted = matched_scale(principal_components(gene_transform(a, "robustnb")), original)
    yield "base", original
    yield STRONG, move(adjusted, 60, 6, dimensions=1)
    yield ADJUST, adjusted
    yield MEAN, move(adjusted, 60, 6, dimensions=0)
    yield DIFFUSION, graph_embedding(adjusted, "diff_binary_20_8_24", original)


def path_for(seed, panel, method):
    return FOLDER / f"{panel}_{seed}_{method}.npz"


def trial(seed, panel):
    start = time.monotonic()
    path = ARCHIVE / f"{seed}.npz"
    with np.load(path) as original:
        counts = original[panel]
    stream = [84231, seed, PANELS.index(panel)]
    rng = np.random.default_rng(stream)
    hs = {m: [] for m in METHODS}
    ds = {m: [] for m in METHODS}
    originals = {}
    for i in range(N + 1):
        a = counts if i == 0 else rng.permuted(counts, axis=0)
        if (a.sum(1) <= 0).any() or len(a) != 600:
            raise ValueError("Zero depth or changed number of observations")
        for m, x in geometries(a):
            h, d = diagram(x)
            if i < 2:
                # Confirm both optimized preprocessing and persistence independently.
                expect, _ = prepare(a, m)
                np.testing.assert_array_equal(expect, x)
                ref, scale = independent_diagram(x, check=i == 0)
                np.testing.assert_array_equal(h, ref)
                if d != scale:
                    raise ValueError("Inconsistent normalization")
            if i == 0:
                originals[m] = x
            hs[m].append(h)
            ds[m].append(d)
    for m in METHODS:
        file = path_for(seed, panel, m)
        scores = np.array([diameter_score(h[:, 1] - h[:, 0], d) for h, d in zip(hs[m], ds[m])])
        pvalue(scores)
        if file.exists():
            with np.load(file) as prev:
                np.testing.assert_array_equal(prev["scores"], scores)
            continue
        save_npz(
            file,
            scores=scores,
            h1=np.concatenate(hs[m]).astype(np.float32),
            offsets=np.cumsum([0] + [len(h) for h in hs[m]]),
            diameters=np.asarray(ds[m]),
            xyz=originals[m],
            source=checksum(counts),
            generator_archive=sha256(path),
            seed=seed,
            kind=panel,
            method=m,
            stream=stream,
        )
    print("Complete", seed, panel, round(time.monotonic() - start, 1), "s", flush=True)


def phase(seed, panel, method):
    from .fit import fit

    source = path_for(seed, panel, method)
    file = ANGLES / source.name
    with np.load(source) as data:
        points = data["xyz"]
        interval = data["h1"][: data["offsets"][1]]
    if not len(interval):
        save_npz(file, source=sha256(source), status="empty H1")
        return
    result = fit(points)
    h = result["h1"]
    np.testing.assert_array_equal(h[np.lexsort(h.T)], interval)
    save_npz(file, source=sha256(source), status="ok", phase=result["phase"], support=result["support"])


def run(group):
    FOLDER.mkdir(parents=True, exist_ok=True)
    ANGLES.mkdir(parents=True, exist_ok=True)
    for seed in DRAWS:
        if not (ARCHIVE / f"{seed}.json").exists():
            raise FileNotFoundError(seed)
        for panel in PANELS if group == "permutations" else ("cycle", "mixed"):
            lock = FOLDER / f"{group}_{panel}_{seed}.lock"
            try:
                with FileLock(str(lock), timeout=0):
                    if group == "permutations":
                        if not all(path_for(seed, panel, m).is_file() for m in METHODS):
                            trial(seed, panel)
                    else:
                        for m in METHODS:
                            source = path_for(seed, panel, m)
                            if not source.is_file():
                                raise FileNotFoundError(f"Complete permutation runs first. Missing {source}")
                            if not (ANGLES / source.name).exists():
                                phase(seed, panel, m)
                                print("Phase", seed, panel, m, flush=True)
            except Timeout:
                continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=["permutations", "phases"])
    run(parser.parse_args().group)
