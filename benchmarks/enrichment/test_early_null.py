"""Check reproducible sampling, diagrams and family adjustment from the exported results."""

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist

from .early_null import OUT, SIZES, SOURCE, STATES, B, N, randomize
from .early_null_summary import summarize


def load_csv(name):
    return pd.read_csv(OUT / name, float_precision="round_trip")


def test_reproducible_nested_matches():
    with np.load(OUT / "draws.npz") as z, np.load(SOURCE / "geometry.npz") as orig:
        assert len(set(z["genes"])) == 2496
        assert B == 99
        assert len(orig["stage"]) == N == 6065
        labels = []
        for var in ["mean", "detection"]:
            boundaries = np.quantile(z[var], np.arange(1, 20) / 20)
            labels.append(np.sum(z[var][:, None] >= boundaries, axis=1))
        joint = labels[0] * 20 + labels[1]
        np.testing.assert_array_equal(z["strata"], joint)
        targets = {k: np.flatnonzero(np.isin(z["genes"], orig[k + "_genes"])) for k in SIZES}
        recreated = randomize(joint, targets)
        for k, count in SIZES.items():
            draws = z[k]
            assert draws.shape == (100, count)
            np.testing.assert_array_equal(draws, recreated[k])
            np.testing.assert_array_equal(z["genes"][draws[0]], orig[k + "_genes"])
            assert (np.diff(draws, axis=1) > 0).all()
            assert len(np.unique(draws, axis=0)) == 100
            for v in draws:
                np.testing.assert_array_equal(np.sort(joint[v]), np.sort(joint[targets[k]]))
        for small, medium, large in zip(z["Small"], z["Medium"], z["Large"], strict=True):
            assert set(small) < set(medium) < set(large)


def test_all_intervals_recover_scores():
    frame = load_csv("scores.csv")
    assert len(frame) == 3 * (B + 1)
    with np.load(OUT / "intervals.npz") as diagrams, np.load(OUT / "draws.npz") as design:
        assert len(diagrams.files) == 2 * len(frame)
        for panel in SIZES:
            sets = design[panel]
            group = frame.loc[frame.panel == panel].sort_values("draw")
            np.testing.assert_array_equal(group.draw, np.arange(B + 1))
            np.testing.assert_array_equal(group.overlap, np.isin(sets, sets[0]).sum(1))
            np.testing.assert_allclose(group.mean_log, design["mean"][sets].mean(1))
            np.testing.assert_allclose(group.detection, design["detection"][sets].mean(1))
            np.testing.assert_allclose(group.gain, group.after_ring - group.before_ring)
            for r in group.to_dict("records"):
                for state in STATES:
                    h = diagrams[f"{panel}_{r['draw']:03d}_{state}"].astype(float)
                    life = np.sort(h[:, 1] - h[:, 0])[::-1]
                    assert len(h) == r[state + "_intervals"]
                    assert np.isfinite(h).all() and (life > 0).all()
                    if len(life):
                        np.testing.assert_allclose(
                            h[(h[:, 1] - h[:, 0]).argmax()], [r[state + "_birth"], r[state + "_death"]]
                        )
                    decay = np.exp2(-np.arange(1, len(life), dtype=float))
                    peak = life[0] if len(life) else 0.0
                    score = (peak - np.dot(life[1:], decay)) * 2 / (np.sqrt(3) * r[state + "_diameter"])
                    assert score == pytest.approx(r[state + "_ring"], abs=1e-12)


def test_examples_and_observations():
    scores = load_csv("scores.csv")
    archive = pd.read_csv(SOURCE / "scores.csv", float_precision="round_trip")
    with (
        np.load(OUT / "examples.npz") as examples,
        np.load(OUT / "intervals.npz") as diagrams,
        np.load(SOURCE / "geometry.npz") as data,
    ):
        for panel in SIZES:
            sub = scores[scores.panel == panel].set_index("draw")
            ref = archive[(archive.panel == panel) & (archive["sample"] == "full")].set_index("state")
            for state in STATES:
                assert sub.loc[0, state + "_ring"] == ref.loc[state, "ring"]
                np.testing.assert_array_equal(diagrams[f"{panel}_000_{state}"], data[f"{panel}_full_{state}_h"])
            for label, rank in [("median", 50), ("max", 99)]:
                draw = examples[f"{panel}_{label}_draw"].item()
                assert sub.loc[1:, "after_ring"].rank(method="first").loc[draw] == rank
                trace = examples[f"{panel}_{label}_trace"]
                assert len(trace) == len(np.unique(trace)) >= 3
                assert 0 <= trace.min() and trace.max() < N
                path = examples[f"{panel}_{label}_after"][trace]
                edge = np.linalg.norm(path - np.roll(path, -1, axis=0), axis=1)
                assert np.float32(edge.max()) == sub.loc[draw, "after_birth"]
                for state in STATES:
                    points = examples[f"{panel}_{label}_{state}"]
                    assert points.shape == (N, 3)
                    assert pdist(points).max() == pytest.approx(sub.loc[draw, state + "_diameter"])


def test_paired_monte_carlo_summary():
    scores = load_csv("scores.csv")
    summary = load_csv("summary.csv")
    actual = summarize(scores.sample(frac=1, random_state=93))
    pd.testing.assert_frame_equal(actual, summary, check_dtype=False)
    p = []
    for row in summary.itertuples():
        part = scores.loc[scores.panel == row.panel].set_index("draw").after_ring
        larger = (part.loc[1:] >= part.loc[0]).sum()
        assert row.after_ring_null_ge == larger
        assert row.p == (larger + 1) / 100
        p.append(row.p)
    ix = np.argsort(p)
    expected = np.maximum.accumulate(np.asarray(p)[ix] * [3, 2, 1]).clip(0, 1)
    np.testing.assert_allclose(summary.p_holm.to_numpy()[ix], expected)
    with pytest.raises(ValueError):
        summarize(scores.iloc[:-1])
