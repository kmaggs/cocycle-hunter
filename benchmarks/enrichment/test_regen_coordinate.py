"""Check the day's cell joins, the topological coordinate and its displayed summaries."""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix

from ..regeneration import STAGES
from .regen_coordinate import OUT, SOURCE


def test_saved_coordinate_wraps_once_on_the_verified_loop():
    with np.load(SOURCE / "geometry.npz") as g, np.load(OUT / "Small.npz") as p:
        t = g["Small_full_after_trace"]
        h = g["Small_full_after_h"]
        x = p["phase"]
        assert x.shape == (6065,) and p["supported"].all()
        np.testing.assert_array_equal(x, p["solution"] % 1)
        longest = np.argmax(h[:, 1] - h[:, 0])
        eps = p["epsilon"].item()
        assert eps == h[longest].mean()
        assert np.count_nonzero((h[:, 0] <= eps) & (h[:, 1] > eps)) == 1
        i, j, a = p["cocycle"].T
        c = coo_matrix((a, (i, j)), shape=(len(x), len(x))).tocsr()
        nxt = np.roll(t, -1)
        assert (c - c.T)[t, nxt].sum() % 3 != 0
        turn = np.angle(np.exp(2j * np.pi * (x[nxt] - x[t]))).sum() / (2 * np.pi)
        np.testing.assert_allclose([p["winding"], abs(turn)], [turn, 1.0])


def test_days_and_markers_match_archived_rows():
    f = pd.read_csv(OUT / "cells.csv", float_precision="round_trip")
    with np.load(SOURCE / "geometry.npz") as g, np.load(OUT / "Small.npz") as p:
        for column, field in [
            ("row", "full_rows"),
            ("stage", "stage"),
            ("library", "library"),
            ("s_mean", "s"),
            ("g2m_mean", "g2m"),
        ]:
            np.testing.assert_allclose(f[column], g[field], rtol=1e-7)
        np.testing.assert_array_equal(f.coordinate, p["phase"])
    labels = {
        "C28": "Castration day 28",
        "R1": "Regen day 1",
        "R2": "Regen day 2",
        "R3": "Regen day 3",
        "R7": "Regen day 7",
    }
    assert set(f.day_label) == set(labels.values())
    assert f.day_label.tolist() == [labels[STAGES[s]] for s in f.stage]
    np.testing.assert_array_equal(f["bin"], np.searchsorted(np.arange(21) / 20, f.coordinate, side="right") - 1)
    np.testing.assert_array_equal(f.in_band, f.bin.isin([1, 2]))
    days = pd.read_csv(OUT / "by_day.csv")
    assert len(days) == 15 and not days.duplicated(["stage", "library"]).any()
    for row in days.itertuples():
        part = f[f.stage == row.stage]
        if row.library != "pooled":
            part = part[part.library == int(row.library)]
        assert row.cells == len(part) > 0 and (part.day_label == row.day_label).all()
        assert row.in_band == part.in_band.sum()
        assert np.isclose(row.percent_in_band, 100 * part.in_band.mean())
    profile = pd.read_csv(OUT / "marker_profile.csv")
    np.testing.assert_array_equal(profile.bin, np.arange(20))
    np.testing.assert_allclose(profile.center, (np.arange(20) + 0.5) / 20)
    for row in profile.itertuples():
        part = f[f.bin == row.bin]
        assert row.cells == len(part) > 0
        np.testing.assert_allclose([row.s_mean, row.g2m_mean], [part.s_mean.mean(), part.g2m_mean.mean()])
