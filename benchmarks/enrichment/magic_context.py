"""How does adding informative or unrelated genes to MAGIC affect the same targets?"""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..pilot150.data import checksum, counts, truth
from ..pilot150.fit import fit, measure
from ..pilot150.geometry import prepare
from ..pilot150.run import path_for
from ..storage import INPUTS, WORK, save_npz, sha256

FOLDER = WORK / "androgen_check" / "magic_context"
CASES = ("target", "same_cycle", "plus_arc", "scrambled_plus_cycle", "scrambled_all", "local")
SEEDS = range(19002, 19021)


def panel(seed, case):
    with np.load(INPUTS / f"circle_{seed}.truth.npz") as label, np.load(INPUTS / f"mixed_{seed}.truth.npz") as mixed:
        np.testing.assert_array_equal(label["ids"], mixed["ids"])
        np.testing.assert_array_equal(label["phase"], mixed["phase"])
    cycle = counts(seed, "cycle")
    first = cycle[:, :150].copy()
    if case in ("target", "local"):
        return first
    if case == "same_cycle":
        return cycle
    if case == "plus_arc":
        return np.column_stack((first, counts(seed, "arc")[:, :150]))
    transfer = counts(seed, "transfer")
    np.testing.assert_array_equal(transfer[:, 150:], cycle[:, 150:])
    if case == "scrambled_plus_cycle":
        return transfer
    if case != "scrambled_all":
        raise ValueError(case)
    background = np.random.default_rng([20261218, seed]).permuted(cycle[:, 150:], axis=0)
    return np.column_stack((transfer[:, :150], background))


def task(spec):
    s, case = spec
    matrix = panel(s, case)
    gc = "magic_10_3_20" if case == "target" else "global_10_3_20"
    method = "gene_robustnb_normal_300_6" if case == "local" else gc
    path = FOLDER / f"{s}_{case}.npz"
    if not path.exists():
        xyz, d = prepare(matrix, method)
        out = fit(xyz, d, use_reduction=case == "local")
        save_npz(path, **out, source=np.array(checksum(matrix)), method=np.array(method))
    with np.load(path) as results:
        if results["source"].item() != checksum(matrix) or results["method"].item() != method:
            raise ValueError("Inconsistent inputs")
        metrics = measure(results, truth(s))
        if s == 19001 and case in ("target", "same_cycle", "local", "scrambled_plus_cycle"):
            prior = path_for(s, "transfer" if case == "scrambled_plus_cycle" else "cycle", method)
            receipt = json.loads(prior.with_suffix(".json").read_text())
            if sha256(prior) != receipt["sha256"]:
                raise ValueError("Unexpected development file")
            np.testing.assert_allclose(metrics["ring"], receipt["ring"], rtol=1e-6)
            if receipt.get("native") is not None:
                np.testing.assert_allclose(metrics["native"], receipt["native"], rtol=1e-6)
    return {"seed": s, "case": case, "method": method, **metrics}


def main():
    FOLDER.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        if path_for(19001, "cycle", "global_10_3_20").exists():
            for r in pool.map(task, [(19001, c) for c in CASES if c not in ("plus_arc", "scrambled_all")]):
                print("Reproduced", r["case"], r["ring"], flush=True)
        rows = []
        for r in pool.map(task, [(s, c) for s in SEEDS for c in CASES]):
            rows.append(r)
            print(len(rows), r["case"], r["seed"], round(r["ring"], 4), round(r["native"], 4), flush=True)
    table = pd.DataFrame(rows)
    print(table.groupby("case")[["native", "rank", "ring"]].agg(["mean", "median", "count"]))
    output = Path(__file__).parent / "androgen-pilot"
    output.mkdir(exist_ok=True)
    table.to_csv(output / "magic_context.csv", index=False)
    arrays = {}
    for seed in SEEDS:
        arrays[f"true_{seed}"] = truth(seed)
        for key in CASES:
            with np.load(FOLDER / f"{seed}_{key}.npz") as a:
                for field in ("phase", "source"):
                    arrays[f"{field}_{seed}_{key}"] = a[field]
    save_npz(output / "magic_angles.npz", **arrays)


if __name__ == "__main__":
    main()
