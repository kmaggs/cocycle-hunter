"""Join blinded all-stage fits to labels and held-out genes after estimation."""

import argparse
from itertools import product

import numpy as np
import pandas as pd

from ..embedding import arc90
from ..phase_metrics import TAU, rank_phase
from ..regeneration import STAGES
from ..statistics import triplet_signs, wrap
from ..storage import save_npz, sha256
from .androgen import DRAWS
from .androgen_grid import ARCHIVED, file_for
from .androgen_phase import key_for
from .androgen_stages import OUT, PANELS, SIZES
from .coverage import require


def marker_fit(x, stage, library, s, g2m):
    """Fraction of within-library variance of S and G2/M signals explained by the three axes."""
    keep = (stage >= 5) & (stage <= 7)
    group = (2 * stage + library)[keep]
    data = np.column_stack([x, s, g2m])[keep]
    for lib in np.unique(group):
        data[group == lib] -= data[group == lib].mean(0)
    a, b = data[:, :3], data[:, 3:]
    beta = np.linalg.lstsq(a, b, rcond=None)[0]
    values = 1 - np.sum((b - a @ beta) ** 2, axis=0) / np.sum(b * b, axis=0)
    return {"s_r2": values[0], "g2m_r2": values[1], "markers_r2": values.mean()}


def chronology(phi, stage, library, scale):
    """Use the pooled direction in both replicate series. Unsupported cells are omitted."""
    keep = np.isfinite(phi)
    z = phi[keep] * TAU
    if scale == "rank":
        z = rank_phase(z)
    unit = np.full(len(phi), np.nan + 0j)
    unit[keep] = np.exp(1j * z)
    rows = []
    out = {}
    for lib in (0, 1, 2):
        groups = [keep & (stage == j) & ((library == lib) if lib else True) for j in range(11)]
        require(all(g.any() for g in groups), "Missing stage for chronology")
        means = np.array([unit[mask].mean() for mask in groups])
        require((np.abs(means) > 1e-12).all(), "Undefined stage direction")
        angles = np.angle(means)
        signs = triplet_signs(angles)
        if not lib:
            direction = 1 if signs.sum() >= 0 else -1
            out[scale + "_sign"] = direction
        ang = ((angles - angles[0]) * direction) % TAU
        score = (1 + direction * signs.mean()) / 2
        col = scale if not lib else f"{scale}_lib{lib}"
        out[col] = score
        out[col + "_min_strength"] = np.min(np.abs(means))
        if scale == "native":
            dist = np.rad2deg(np.abs(wrap(angles - angles[0])))
            out[col + "_c28_deg"] = dist[4]
            out[col + "_r28_deg"] = dist[-1]
            out[col + "_return_deg"] = dist[4] - dist[-1]
        for j, name in enumerate(STAGES):
            rows.append(
                {
                    "scale": scale,
                    "library": lib,
                    "stage": j,
                    "label": name,
                    "supported": int(groups[j].sum()),
                    "mean": (angles[j] / TAU) % 1,
                    "strength": abs(means[j]),
                    "oriented": ang[j] / TAU,
                }
            )
    return out, rows


def collect(partial=False, study=ARCHIVED):
    scores = []
    by_stage = []
    all_data = {}
    cells = []
    source = sha256(study.out / "inputs.json")
    with np.load(OUT / "design.npz") as a:
        for p, draw, n, pipe in product(PANELS, DRAWS, SIZES, study.pipes):
            spec = {"genes": p, "draw": draw, "cells": n, "pipeline": pipe}
            key = key_for(p, draw, n, pipe)
            layer, state = study.pipes[pipe]
            file = file_for(p, draw, n, layer, 0, study)
            j = DRAWS.index(draw)
            rows, stage, library, subtype, s, g2m = [
                a[k][j, :n] for k in ["rows", "stage", "library", "subtype", "s", "g2m"]
            ]
            with np.load(file) as g:
                require(g["source"].item() == source, "Stale geometry")
                np.testing.assert_array_equal(g["cols"], a[f"genes{p}"][0])
                xyz = g[state]
                h = g[state + "_h"]
                ring = g[state + "_ring"].item()
                diameter = g[state + "_diameter"].item()
            row = {**spec, "ring": ring, **marker_fit(xyz, stage, library, s, g2m)}
            scores.append(row)
            path = study.cache / "phases" / (key + ".npz")
            if partial and not path.exists():
                continue
            with np.load(path) as fit:
                require(fit["input_hash"].item() == sha256(file), "Mismatched phase fit")
                data = {field: fit[field] for field in fit.files if field != "input_hash"}
            trace, phase, ok = data["trace"], data["phase"], data["support"]
            require(np.array_equal(ok, np.isfinite(phase)), "Support mismatch")
            row.update(
                {
                    "supported": ok.sum(),
                    "coverage": ok.mean(),
                    "arc90_deg": arc90(phase[ok] * TAU),
                    "trace_n": len(trace),
                    "trace_early": np.isin(stage[trace], [5, 6, 7]).mean(),
                    "trace_stages": len(np.unique(stage[trace])),
                    "engine": data["engine"].item(),
                    "midpoint_classes": data["active"].item(),
                }
            )
            for scale in ["native", "rank"]:
                summary, details = chronology(phase, stage, library, scale)
                row.update(summary)
                by_stage.extend([{**spec, **v} for v in details])
            if not partial:
                all_data.update(
                    {
                        f"{key}_{k}": v
                        for k, v in {**data, "xyz": xyz, "h": h, "ring": ring, "diameter": diameter}.items()
                    }
                )
                cells.append(
                    pd.DataFrame(
                        {
                            **spec,
                            "row": rows,
                            "stage": stage,
                            "library": library,
                            "subtype": subtype,
                            "s": s,
                            "g2m": g2m,
                            "coordinate": phase,
                            "supported": ok,
                            "on_trace": np.isin(np.arange(n), trace),
                        }
                    )
                )
    table = pd.DataFrame(scores)
    if not partial:
        require(len(table) == study.observed_count and table.native.notna().all(), "Incomplete phase results")
        table.to_csv(study.out / "observed.csv", index=False)
        pd.DataFrame(by_stage).to_csv(study.out / "stages.csv", index=False)
        save_npz(study.out / "geometry.npz", **all_data)
        pd.concat(cells).to_csv(study.out / "cells.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--partial", action="store_true")
    f = collect(cli.parse_args().partial)
    g = f.groupby(["genes", "cells", "pipeline"])
    print(
        g[["ring", "markers_r2", "trace_early", "native", "rank", "arc90_deg", "native_return_deg"]]
        .median()
        .round(3)
        .assign(complete=g.native.count())
        .to_string()
    )
