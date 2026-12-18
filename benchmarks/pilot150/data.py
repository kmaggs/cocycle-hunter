"""Build size-matched spliced panels. Simulation labels are used only to assemble data or score fits."""

import hashlib

import numpy as np

from ..storage import INPUTS, WORK

BASE = WORK / "pilot150"
DEVELOP = 19001
CHECK = tuple(range(19002, 19021))


def counts(seed, condition="cycle", index=0):
    if condition == "mixed":
        return mixed_counts(seed)
    if seed > 20000:
        if condition not in {"arc", "cycle", "shuffle"}:
            raise ValueError(condition)
        with np.load(BASE / "independent" / f"{seed}.npz") as archive:
            a = archive["arc" if condition == "arc" else "cycle"]
        if condition == "shuffle":
            a = np.random.default_rng([81236, seed, index]).permuted(a, axis=0)
        return np.ascontiguousarray(a)
    if condition in ("cycle", "shuffle", "transfer"):
        with np.load(INPUTS / f"circle_{seed}.npz") as src:
            all_counts = src["S"]
        if condition in ("shuffle", "transfer"):
            rng = np.random.default_rng([81236, seed, index])
            n = 300 if condition == "shuffle" else 150
            all_counts[:, :n] = rng.permuted(all_counts[:, :n], axis=0)
    elif condition == "arc":
        # The first 150 arc genes in the same order used in the original small control.
        with np.load(INPUTS / f"arc_{seed}.truth.npz") as label, np.load(INPUTS / f"mixed_{seed}.truth.npz") as mixed:
            pos = {gene: i for i, gene in enumerate(mixed["genes"])}
            chosen = list(label["genes"])
            extra = sorted(gene for gene in pos if gene.startswith("A") and gene not in chosen)
            columns = [pos[g] for g in chosen + extra]
        with np.load(INPUTS / f"mixed_{seed}.npz") as src:
            all_counts = src["S"][:, columns]
    else:
        raise ValueError(condition)
    if all_counts.shape != (3000, 300) or np.any(all_counts[:, :150].sum(axis=1) <= 0):
        raise ValueError("Unexpected matrix size or zero cell depth")
    if condition in ("cycle", "arc") and seed <= 19020:
        small = "circle_small" if condition == "cycle" else "arc"
        with np.load(INPUTS / f"{small}_{seed}.npz") as check:
            np.testing.assert_array_equal(check["S"], all_counts[:600, :150])
    return np.ascontiguousarray(all_counts)


def truth(seed):
    if seed > 20000:
        with np.load(BASE / "independent" / f"{seed}.npz") as archive:
            return archive["true"].astype(float)
    with np.load(INPUTS / f"circle_{seed}.truth.npz") as labels:
        return labels["phase"].astype(float)


def checksum(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def mixed_counts(seed):
    if seed > 20000:
        with np.load(BASE / "independent" / f"{seed}.npz") as src, np.load(BASE / "labels" / f"{seed}.npz") as refs:
            return np.column_stack((src["cycle"], src["arc"]))[:, refs["order"]]
    with np.load(INPUTS / f"mixed_{seed}.truth.npz") as ref, np.load(INPUTS / f"mixed_small_{seed}.truth.npz") as sub:
        positions = {g: i for i, g in enumerate(ref["genes"])}
        columns = [positions[g] for g in sub["genes"]]
        np.testing.assert_array_equal(ref["ids"][:600], sub["ids"])
        if np.char.startswith(sub["genes"], "A").sum() != 150 or len(set(columns)) != 300:
            raise ValueError("Unexpected mixed panel")
    with np.load(INPUTS / f"mixed_{seed}.npz") as source, np.load(INPUTS / f"mixed_small_{seed}.npz") as small:
        m = source["S"][:, columns]
        np.testing.assert_array_equal(m[:600], small["S"])
        return np.ascontiguousarray(m)


def gradient(seed):
    path = BASE / "labels" / f"{seed}.npz" if seed > 20000 else INPUTS / f"mixed_{seed}.truth.npz"
    with np.load(path) as ref:
        return ref["arc"], ref["folds"]
