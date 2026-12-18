"""Check whether storing fresh integer counts in the simulator's float32 arrays mattered."""

import numpy as np

from ..statistics import diameter_score
from ..storage import integers
from .data import counts
from .gallery import read
from .generate import CALIBRATION, EVALUATION
from .geometry import prepare
from .jobs import DIFFUSION, jobs
from .low_memory import diagram
from .records import require
from .replication import FOLDER, mixed_negative
from .tables import calibrated, write


def panels():
    for group in ("calibrate", "test"):
        for seed, panel, method in jobs(group):
            a, r = read(seed, method, panel)
            yield seed, panel, method, counts(seed, panel), a["xyz"], r["ring"]
    for seed in CALIBRATION + EVALUATION:
        for panel in ("noise300", "gradient_noise"):
            with np.load(FOLDER / f"{panel}_{seed}.npz") as a:
                yield seed, panel, DIFFUSION, mixed_negative(seed, panel), a["xyz"], a["scores"][0]


def check():
    records = []
    for i, (seed, panel, method, source, reference, score) in enumerate(panels()):
        integral = integers(source)
        np.testing.assert_array_equal(source, integral)
        xyz, _ = prepare(integral, method)
        h, d = diagram(xyz)
        score32 = diameter_score(h[:, 1] - h[:, 0], d)
        records.append(
            {
                "split": "calibration" if seed in CALIBRATION else "evaluation",
                "seed": seed,
                "panel": panel,
                "genes": source.shape[1],
                "method": method,
                "input_dtype": source.dtype.name,
                "largest_coordinate_change": np.max(abs(xyz - reference)),
                "score_original": score,
                "score_int32": score32,
                "absolute_change": abs(score - score32),
            }
        )
        if i % 20 == 0:
            print("Checked", i + 1, seed, panel, method, flush=True)
    require(len(records) == 312 + 320 + 118, "Missing precision checks")

    # The 300-gene controls are supplied here too, with their recomputed scores.
    def thresholds(key):
        return list(calibrated([dict(r, ring=r[key]) for r in records], include_controls=False))

    old, new = thresholds("score_original"), thresholds("score_int32")
    require(len(old) == len(new) == 690, "Missing calibration records")
    calls = []
    for before, after in zip(old, new):
        if before["split"] != "evaluation":
            continue
        require(all(before[k] == after[k] for k in ("panel", "seed", "method")), "Different conditions")
        calls.append(
            {k: before[k] for k in ("panel", "seed", "method")}
            | {
                "cutoff_original": before["cutoff"],
                "cutoff_int32": after["cutoff"],
                "call_original": before["positive"],
                "call_int32": after["positive"],
            }
        )
    write("precision_scores.csv", records)
    write("precision_calls.csv", calls)
    print("Maximum change in score", max(r["absolute_change"] for r in records))
    print("Changes to calibrated decisions", sum(r["call_original"] != r["call_int32"] for r in calls), len(calls))


if __name__ == "__main__":
    check()
