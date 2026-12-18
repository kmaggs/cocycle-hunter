"""New 600-cell panels from the original generator, kept separate from all screening data."""

import time
from pathlib import Path

import numpy as np

from .. import simulate
from ..storage import INPUTS, integers, save_npz, sha256, write_json
from .data import BASE

DRAWS = tuple(range(22001, 22101))
PANELS = ("shuffle", "arc", "cycle", "mixed", "gradient_noise")
ARCHIVE = BASE / "fresh"
ORIGINAL = {"shuffle": "shuffle", "arc": "arc", "cycle": "circle_small", "mixed": "mixed_small"}


def simulate_panels(seed):
    sample = {}
    names = {f"{name}_{seed}": panel for panel, name in ORIGINAL.items()}

    def capture(key, S, *, ids, genes, cell_info, **kwargs):
        if key not in names:
            return
        panel = names[key]
        sample[panel] = integers(S)
        sample[panel + "_genes"] = np.asarray(genes, dtype=str)
        fields = {
            "ids": np.asarray(ids, dtype=str),
            "true": cell_info["phase"],
            "gradient": cell_info["arc"],
            "folds": cell_info["folds"],
        }
        for name, value in fields.items():
            np.testing.assert_array_equal(sample.setdefault(name, value), value)

    save = simulate.save_task
    try:
        simulate.save_task = capture
        simulate.simulate_pair(seed)
    finally:
        simulate.save_task = save
    np.testing.assert_array_equal(np.sort(sample["cycle"], axis=0), np.sort(sample["shuffle"], axis=0))
    np.testing.assert_array_equal(sample["cycle_genes"], sample["shuffle_genes"])
    ids = np.r_[sample["cycle_genes"], sample["arc_genes"]]
    pos = {g: i for i, g in enumerate(ids)}
    order = [pos[g] for g in sample["mixed_genes"]]
    if sorted(order) != list(range(300)):
        raise ValueError("Unexpected ordering of panel")
    for panel, key in (("mixed", "cycle"), ("gradient_noise", "shuffle")):
        a = np.column_stack((sample[key], sample["arc"]))[:, order]
        np.testing.assert_array_equal(sample.setdefault(panel, a), a)
    sample["gradient_noise_genes"] = sample["mixed_genes"]
    for panel in PANELS:
        a = sample[panel]
        if a.shape != (600, 300 if panel in ("mixed", "gradient_noise") else 150):
            raise ValueError("Wrong panel size")
        columns = ((a > 0).sum(0) >= 3) & (np.ptp(a, axis=0) > 0)
        if (a[:, columns].sum(1) <= 0).any():
            raise ValueError("Zero coverage")
        sample[panel] = np.ascontiguousarray(a[:, columns])
        sample[panel + "_genes"] = sample[panel + "_genes"][columns]
    return sample


def generate(seed):
    import json

    path = ARCHIVE / f"{seed}.npz"
    meta = path.with_suffix(".json")
    provenance = {
        "generator": sha256(Path(simulate.__file__)),
        "source": sha256(Path("examples/Synthetic/lederer_utils.py")),
        "seed": seed,
    }
    if meta.is_file():
        if json.loads(meta.read_text()) != dict(provenance, sha256=sha256(path)):
            raise ValueError("Inconsistent saved draw")
        return
    start = time.monotonic()
    sample = simulate_panels(seed)
    if seed == 19001:
        for panel, key in ORIGINAL.items():
            with (
                np.load(INPUTS / f"{key}_{seed}.npz") as original,
                np.load(INPUTS / f"{key}_{seed}.truth.npz") as labels,
            ):
                np.testing.assert_array_equal(original["S"], sample[panel])
                for field, col in (
                    ("ids", "ids"),
                    ("phase", "true"),
                    ("arc", "gradient"),
                    ("folds", "folds"),
                    ("genes", panel + "_genes"),
                ):
                    np.testing.assert_array_equal(labels[field], sample[col])
    save_npz(path, **sample)
    write_json(meta, dict(provenance, sha256=sha256(path)))
    print("Generated", seed, [sample[p].shape[1] for p in PANELS], round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    for draw in (19001,) + DRAWS:
        generate(draw)
