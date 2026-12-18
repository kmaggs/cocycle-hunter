"""Small regression checks for the saved exploratory panels."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..statistics import diameter_score

OUT = Path(__file__).parent / "androgen-pilot"


def test_observed_panels():
    with np.load(OUT / "geometry.npz", allow_pickle=False) as data:
        panels, bins = data["panels"], data["bins"]
        assert panels.shape == (1000, 93)
        assert (np.diff(panels, axis=1) > 0).all()
        assert (np.sort(bins[panels], axis=1) == np.sort(bins[panels[0]])).all()
        for group in ["pooled", "l1", "panel"]:
            for i, seed in enumerate((49001, 49002, 49003)):
                for j, processing in enumerate(("before", "after")):
                    key = f"{seed}_{processing}"
                    h = data[f"{group}_h_{key}"]
                    diameter = float(data[f"{group}_diameter_{key}"])
                    assert data[f"{group}_scores"][i, j] == diameter_score(h[:, 1] - h[:, 0], diameter)
                    path = data[f"{group}_path_{key}"]
                    xyz = data[f"{group}_cloud_{key}"]
                    assert xyz.shape == (1100, 3) and len(np.unique(path)) == len(path)
                    lengths = np.linalg.norm(xyz[path] - xyz[np.roll(path, 1)], axis=1)
                    assert np.float32(lengths.max()) == h[np.argmax(h[:, 1] - h[:, 0]), 0]


def test_median_tail_counts():
    df = pd.read_csv(OUT / "matched.csv", index_col="panel")
    for when, total in [("before", 365), ("after", 469)]:
        x = df[[f"{when}_{d}" for d in (49001, 49002, 49003)]].median(axis=1)
        np.testing.assert_allclose(x, df[when + "_median"])
        assert (x.loc[1:] >= x.loc[0]).sum() == total
    assert (df.increase.loc[1:] >= df.increase.loc[0]).sum() == 497
    panel = pd.read_csv(OUT / "panel_depth.csv", index_col="panel")
    y = panel.median(axis=1)
    assert (y.loc[1:] >= y.loc[0]).sum() == 262
    assert (panel.loc[:-1] >= panel.loc[0]).sum().tolist() == [0, 43, 7]


def test_synthetic_context():
    df = pd.read_csv(OUT / "magic_context.csv")
    assert len(df) == 114 and df.groupby("seed").case.nunique().tolist() == [6] * 19
    with np.load(OUT / "magic_angles.npz", allow_pickle=False) as fits:
        for row in df.itertuples():
            t = fits[f"true_{row.seed}"]
            p = fits[f"phase_{row.seed}_{row.case}"]
            assert p.shape == t.shape == (3000,)
            expected = max(abs(np.exp(1j * (p + sign * t)).mean()) for sign in [-1, 1])
            np.testing.assert_allclose(row.native, expected, atol=1e-12)
