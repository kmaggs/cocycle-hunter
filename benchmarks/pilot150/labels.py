"""Recover the same mixture order, gradient and folds for the fresh independent draws."""

import numpy as np

from .. import simulate
from ..storage import save_npz
from .data import BASE, gradient, mixed_counts
from .generate import DEST, EVALUATION


def supplement(seed):
    records = {}

    def capture(key, S, *, ids, genes, cell_info, **kwargs):
        if key == f"circle_{seed}":
            records["true"] = cell_info["phase"]
            records["arc"] = cell_info["arc"]
            records["folds"] = cell_info["folds"]
        if key == f"mixed_{seed}":
            records["counts"] = S
            records["genes"] = genes
        if key == f"mixed_small_{seed}":
            records["mixed"] = genes
            records["small"] = S

    save = simulate.save_task
    try:
        simulate.save_task = capture
        simulate.simulate_pair(seed)
    finally:
        simulate.save_task = save
    with np.load(DEST / f"{seed}.npz") as original:
        np.testing.assert_array_equal(original["true"], records["true"])
        pos = {g: i for i, g in enumerate(np.r_[original["genes"], original["arc_genes"]])}
        order = np.array([pos[g] for g in records["mixed"]])
        panel = np.column_stack((original["cycle"], original["arc"]))[:, order]
    idx = {g: i for i, g in enumerate(records["genes"])}
    np.testing.assert_array_equal(panel, records["counts"][:, [idx[g] for g in records["mixed"]]])
    np.testing.assert_array_equal(panel[:600], records["small"])
    if seed == 19001:
        np.testing.assert_array_equal(panel, mixed_counts(seed))
        for v, w in zip(gradient(seed), (records["arc"], records["folds"])):
            np.testing.assert_array_equal(v, w)
    save_npz(BASE / "labels" / f"{seed}.npz", order=order, arc=records["arc"], folds=records["folds"])
    print("Checked", seed, flush=True)


if __name__ == "__main__":
    for seed in (19001,) + EVALUATION:
        supplement(seed)
