"""Consistency and independent H1 checks on the archived prostate cell-cycle panels."""

import numpy as np
import pandas as pd
import pytest
from ripser import ripser
from scipy.spatial.distance import pdist, squareform

from ..pilot150.low_memory import intervals
from ..statistics import diameter_score
from .early_hvg import COHORTS, OUT, SIZES, loop_path


def test_membership_and_sampling():
    p = pd.read_csv(OUT / "panels.csv")
    assert not p.duplicated(["VeloCycle set", "Mouse gene"]).any()
    with np.load(OUT / "geometry.npz") as d:
        held_out = set(d["s_genes"]) | set(d["g2m_genes"])
        assert (len(d["s_genes"]), len(d["g2m_genes"]), len(held_out)) == (17, 26, 43)
        for name, n in SIZES.items():
            expected = p.loc[(p["VeloCycle set"] == name) & p["Early regeneration HVG"], "Mouse gene"]
            assert len(expected) == n
            assert set(d[name + "_genes"]) == set(expected)
            assert not held_out.intersection(expected)
        np.testing.assert_array_equal(d["full_rows"], np.arange(6065))
        for cohort in COHORTS:
            rows = d[cohort + "_rows"]
            assert len(rows) == len(np.unique(rows))
            counts = np.unique(d["stage"][rows] * 10 + d["library"][rows], return_counts=True)
            np.testing.assert_array_equal(counts[0], [41, 42, 51, 52, 61, 62, 71, 72, 81, 82])
            if cohort != "full":
                assert np.all(counts[1] == 50)


@pytest.mark.parametrize("panel", list(SIZES))
def test_persistence(panel):
    records = pd.read_csv(OUT / "scores.csv", dtype={"sample": str})
    scores = records[records.panel == panel]
    assert set(zip(scores["sample"], scores.state, strict=True)) == {
        (c, s) for c in COHORTS for s in ["before", "after"]
    }
    assert len(scores) == 8
    with np.load(OUT / "geometry.npz") as d:
        for row in scores.itertuples():
            k = f"{panel}_{row.sample}_{row.state}"
            x, h, t = d[k], d[k + "_h"], d[k + "_trace"]
            assert x.shape == (row.cells, 3) and row.cells == len(d[row.sample + "_rows"])
            assert row.genes == SIZES[panel] and len(h) == row.intervals
            assert row.neighbors == (row.cells // 10 if row.state == "after" else 0)
            assert len(set(t)) == len(t) >= 3 and t.min() >= 0 and t.max() < len(x)
            life = h[:, 1] - h[:, 0]
            assert np.all(life > 0)
            np.testing.assert_allclose(h[life.argmax()], [row.birth, row.death])
            np.testing.assert_allclose(np.sort(life)[-2:], [row.second, row.longest])
            length = np.linalg.norm(x[t] - x[np.roll(t, -1)], axis=1).astype(np.float32)
            assert length.max() == h[life.argmax(), 0]
            diam = pdist(x).max()
            np.testing.assert_allclose([diam, diameter_score(life, diam)], [row.diameter, row.ring], atol=1e-12)
            if row.cells == 500:
                result = ripser(
                    squareform(pdist(x).astype(np.float32)), distance_matrix=True, coeff=3, do_cocycles=True
                )
                ref = result["dgms"][1]
                np.testing.assert_array_equal(h, ref[np.lexsort(ref.T)])
                cocycle = result["cocycles"][1][np.argmax(ref[:, 1] - ref[:, 0])]
                u, v, w = cocycle.T
                a = np.zeros((len(x), len(x)), dtype=int)
                a[u, v], a[v, u] = w, -w
                assert a[t, np.roll(t, -1)].sum() % 3 != 0


def test_tied_distance_uses_a_verified_cycle():
    # A quadrilateral with exactly one longest side plus another pair at the same distance.
    x = np.array([[0.0, 0.0], [0.9, 0.0], [1.0, 1.0], [0.0, 1.0], [4.0, 1.0], [4.1, 2.0]])
    d = squareform(pdist(x).astype(np.float32))
    h, c = intervals(d, representative=True)
    assert len(h) == 1 and (np.triu(d, 1) == h[0, 0]).sum() == 2
    path = loop_path(d, h, c)
    assert set(path) == {0, 1, 2, 3}
    assert not loop_path(d, h, np.zeros_like(c)).size
