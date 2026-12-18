"""Paired annotation of early coordinates using a shared, disjoint marker list."""

from itertools import product

import numpy as np
import pandas as pd

from ...storage import save_npz
from ..coverage import require
from .biology import OUT, record
from .core import REFS, SAMPLES
from .screen import check_inputs, design


def peak_angles(phase, labels, signal):
    data = np.column_stack([np.cos(2 * np.pi * phase), np.sin(2 * np.pi * phase), signal])
    for lib in np.unique(labels):
        data[labels == lib] -= data[labels == lib].mean(0)
    beta = np.linalg.lstsq(data[:, :2], data[:, 2:], rcond=None)[0]
    if np.linalg.matrix_rank(data[:, :2]) < 2 or not (np.linalg.norm(beta, axis=0) > 1e-12).all():
        return np.full(2, np.nan)
    return np.degrees(np.arctan2(beta[1], beta[0])) % 360


def paired():
    check_inputs()
    d = design()
    used = d["available"].any(0) & (d["single_early"] | d["two_early"])
    columns = [np.flatnonzero(d[k] & ~used) for k in ("s", "g2m")]
    require([len(a) for a in columns] == [18, 27], "Disjoint markers")
    arrays = {"s_cols": columns[0], "g2m_cols": columns[1]}
    rows = []
    for r, s, name in product(("primary", "second", "second_hvg"), SAMPLES, REFS[1:]):
        row, _, coords = record(r, s, name, marker_lists=columns)
        p = list(d["terms"]).index(name)
        key = f"{r}_{s}_{p:02}_"
        if coords:
            ok = coords[key + "support"]
            ids = coords[key + "rows"][ok]
            labels = 2 * d["stage"][ids] + d["library"][ids]
            angles = peak_angles(coords[key + "phase"][ok], labels, coords[key + "signals"][ok])
            row.update(s_peak=angles[0], g2m_peak=angles[1], gap_deg=abs((angles[1] - angles[0] + 180) % 360 - 180))
            if r == "primary":
                with np.load(OUT / "main.npz") as orig:
                    np.testing.assert_array_equal(coords[key + "phase"], orig[key + "phase"])
            arrays.update(coords)
        rows.append(row)
        if len(rows) % 15 == 0:
            print(len(rows), "of 90", flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "paired-markers.csv", index=False)
    save_npz(OUT / "paired-markers.npz", **arrays)
    summary = data.groupby(["recipe", "pathway"])
    print(summary.status.value_counts().to_string())
    print(summary[["s_r2", "g2m_r2", "gap_deg", "arc90_deg"]].median().round(3).to_string())


if __name__ == "__main__":
    paired()
