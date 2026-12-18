"""Compare each target to the same 99 matched gene sets at all settings."""

from itertools import product

import numpy as np
import pandas as pd

from ..storage import save_npz, sha256
from .androgen import DRAWS
from .androgen_grid import ARCHIVED, file_for
from .androgen_phase import key_for
from .androgen_stages import OUT, PANELS, SIZES, B
from .coverage import require
from .early_null_summary import metrics

KEY = ["genes", "cells", "pipeline"]
SUMMARY = [
    "native",
    "rank",
    "native_c28_deg",
    "native_r28_deg",
    "native_return_deg",
    "arc90_deg",
    "trace_early",
    "trace_n",
    "trace_stages",
    "coverage",
    "markers_r2",
    "s_r2",
    "g2m_r2",
    "native_lib1",
    "native_lib2",
    "rank_lib1",
    "rank_lib2",
    "native_min_strength",
    "rank_min_strength",
]


def collect(study=ARCHIVED, mean_log=None):
    rows = []
    controls = []
    lookup = {v: k for k, v in study.pipes.items()}
    source = sha256(study.out / "inputs.json")
    with np.load(OUT / "design.npz") as d:
        if mean_log is None:
            mean_log = d["mean"]
        for p in PANELS:
            matched = d[f"genes{p}"]
            for i, cols in enumerate(matched):
                controls.append(
                    {
                        "genes": p,
                        "control": i,
                        "mean_log": mean_log[cols].mean(),
                        "detection": d["detection"][cols].mean(),
                        "overlap": np.isin(cols, matched[0]).sum(),
                    }
                )
            for n in SIZES:
                diagrams = {}
                for i, draw, layer in product(range(B + 1), DRAWS, study.layers):
                    with np.load(file_for(p, draw, n, layer, i, study)) as f:
                        require(f["source"].item() == source, "Changed design")
                        np.testing.assert_array_equal(f["cols"], matched[i])
                        for state in ("before", "after"):
                            pipe = lookup[layer, state]
                            h = f[state + "_h"]
                            stats = metrics(h, f[state + "_diameter"].item())
                            require(stats["ring"] == f[state + "_ring"].item(), "Score drift")
                            k = key_for(p, draw, n, pipe) + f"_{i:03d}"
                            diagrams[k] = h.astype(np.float32)
                            np.testing.assert_array_equal(diagrams[k], h)
                            rows.append({"genes": p, "cells": n, "pipeline": pipe, "control": i, "draw": draw, **stats})
                save_npz(study.out / "diagrams" / f"p{p}_{n}.npz", **diagrams)
                print("Saved", p, n, len(diagrams), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(study.out / "scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(controls).to_csv(study.out / "matching.csv", index=False)
    return table


def summarize(scores, obs, study=ARCHIVED):
    require(
        len(scores) == (B + 1) * study.observed_count and not scores.duplicated([*KEY, "control", "draw"]).any(),
        "Missing trial",
    )
    paired = obs.merge(scores[scores.control == 0], on=[*KEY, "draw"], validate="one_to_one", suffixes=("", "_check"))
    require(len(paired) == study.observed_count, "Missing observed readouts")
    np.testing.assert_allclose(paired.ring, paired.ring_check, rtol=1e-12)
    medians = scores.groupby([*KEY, "control"]).ring.median().reset_index()
    rows = []
    for p, n, pipe in product(PANELS, SIZES, study.pipes):

        def part(f, p=p, n=n, pipe=pipe):
            return f[(f.genes == p) & (f.cells == n) & (f.pipeline == pipe)]

        reference = part(medians).set_index("control").sort_index().ring
        np.testing.assert_array_equal(reference.index, np.arange(B + 1))
        score = reference.loc[0]
        ref = reference.loc[1:]
        count = int((ref >= score).sum())
        fits = part(obs).sort_values("draw")
        np.testing.assert_array_equal(fits.draw, DRAWS)
        require(np.isfinite(fits[SUMMARY].to_numpy()).all(), "Missing statistic")
        rows.append(
            {
                "genes": p,
                "cells": n,
                "pipeline": pipe,
                "ring": score,
                "ring_min": fits.ring.min(),
                "ring_max": fits.ring.max(),
                "null_median": ref.median(),
                "null_ge": count,
                "p_nominal": (1 + count) / (B + 1),
                **fits[SUMMARY].median().to_dict(),
                "min_coverage": fits.coverage.min(),
                "native_min": fits.native.min(),
                "native_max": fits.native.max(),
                "rank_min": fits["rank"].min(),
                "rank_max": fits["rank"].max(),
            }
        )
    return pd.DataFrame(rows), medians


def export(study=ARCHIVED, mean_log=None):
    table = collect(study, mean_log)
    final, med = summarize(table, pd.read_csv(study.out / "observed.csv", float_precision="round_trip"), study)
    med.to_csv(study.out / "medians.csv", index=False)
    final.to_csv(study.out / "summary.csv", index=False)
    print(
        final[
            [
                *KEY,
                "ring",
                "null_median",
                "null_ge",
                "native",
                "rank",
                "native_return_deg",
                "arc90_deg",
                "trace_early",
                "markers_r2",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    export()
