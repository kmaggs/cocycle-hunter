"""Create the exact same panels as the saved generator in a separate pilot folder."""

import argparse
import time
from pathlib import Path

import numpy as np

from .. import simulate
from ..storage import INPUTS, save_npz, sha256, write_json
from .data import BASE, counts

DEST = BASE / "independent"
CALIBRATION = tuple(range(21001, 21040))
EVALUATION = tuple(range(21101, 21121))


def generate(seed):
    file = DEST / f"{seed}.npz"
    if file.exists():
        import json

        if sha256(file) != json.loads(file.with_suffix(".json").read_text())["sha256"]:
            raise ValueError("Invalid saved draw")
        return
    start = time.monotonic()
    captured = {}

    # Capture only the specific in-memory matrices for this pilot, without changing source data.
    def capture(key, S, *, ids, genes, cell_info, **kwargs):
        if key == f"circle_{seed}":
            captured.update(cycle=S[:, :150], true=cell_info["phase"], rows=ids, genes=genes[:150])
        if key == f"mixed_{seed}":
            names = list(genes)
            captured["mixed"] = S
            captured["names"] = names
        if key == f"arc_{seed}":
            positions = [captured["names"].index(g) for g in genes]
            arc = captured.pop("mixed")[:, positions]
            np.testing.assert_array_equal(arc[:600], S)
            captured.update(arc=arc, arc_genes=genes)
            del captured["names"]

    save = simulate.save_task
    try:
        simulate.save_task = capture
        simulate.simulate_pair(seed)
    finally:
        simulate.save_task = save
    for kind in ("cycle", "arc"):
        s = captured[kind]
        if s.shape != (3000, 150) or (s.sum(1) <= 0).any() or ((s > 0).sum(0) < 3).any():
            raise ValueError("Unexpected count matrix")
    if seed == 19001:
        for kind in ("cycle", "arc"):
            np.testing.assert_array_equal(captured[kind], counts(seed, kind)[:, :150])
        with np.load(INPUTS / f"circle_{seed}.truth.npz") as original:
            np.testing.assert_array_equal(captured["true"], original["phase"])
            np.testing.assert_array_equal(captured["rows"], original["ids"].astype(int))
            np.testing.assert_array_equal(captured["genes"], original["genes"][:150])
    save_npz(file, **captured)
    write_json(
        file.with_suffix(".json"),
        {
            "sha256": sha256(file),
            "seed": seed,
            "generator": sha256(Path(simulate.__file__)),
            "source": sha256(Path("examples/Synthetic/lederer_utils.py")),
        },
    )
    print("Generated", seed, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=["verify", "independent"])
    args = p.parse_args()
    generate(19001)
    if args.group == "independent":
        for seed in CALIBRATION + EVALUATION:
            generate(seed)
