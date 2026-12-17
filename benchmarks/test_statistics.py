from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from statsmodels.stats.multitest import multipletests

from .phase_metrics import TAU
from .statistics import (
    bootstrap_means,
    diameter_score,
    distance_correlation,
    harmonic_fit,
    holm,
    orientation,
    permutation_signs,
    phase_diagnostics,
    ridge_readout,
    stage_test,
    triplet_score,
    triplet_signs,
    wrap,
)
from .summaries import directions, mixture_joint, prostate_contrasts


def test_joint_draws_align_both_targets_and_keep_ties():
    columns = ["panel", "method", "draw", "agreement", "arc_gain"]
    pairs = [(0.8, 0.1), (0.4, 0.6), (0.7, 0.6), (0.1, -0.01), (0.5 + 1e-14, 0.7), (0.7, 0.2)]
    frame = pd.DataFrame(
        [("mixed", "pca", i, 0.5, 0.2) for i in reversed(range(len(pairs)))]
        + [("mixed", "chunter", i, a, b) for i, (a, b) in enumerate(pairs)]
        + [("mixed", "chunter", 9, 0.9, 0.1), ("circle", "pca", 9, 0.1, 0.8)],
        columns=columns,
    )
    row = mixture_joint(frame).iloc[0]
    assert row["first"] == "chunter" and row["second"] == "pca"
    assert row.n == 6 and row.ties == 2
    assert row.first_both == row.second_both == row.first_phase_only == row.first_gradient_only == 1
    with pytest.raises(ValueError, match="duplicate"):
        mixture_joint(pd.concat([frame, frame.iloc[:1]]))


def test_prostate_differences_require_matching_draw_and_scale():
    values = pd.DataFrame(
        [
            ("prostate", "rank", 1, "pca", 0.8, 0.1),
            ("prostate", "rank", 1, "chunter", 0.6, 0.5),
            ("prostate", "rank", 1, "dpt", 0.5, np.nan),
            ("prostate", "rank", 2, "chunter", 0.9, 0.2),
            ("prostate", "native", 2, "pca", 0.9, 0.1),
        ],
        columns=["panel", "scale", "draw", "method", "triplets", "contrast"],
    )
    result = prostate_contrasts(values).set_index(["minus", "metric"], verify_integrity=True)
    assert len(result) == 3 and (result.n == 1).all()
    assert result.at[("pca", "triplets"), "mean"] == pytest.approx(-0.2)
    assert result.at[("pca", "contrast"), "mean"] == pytest.approx(0.4)
    assert result.at[("dpt", "triplets"), "mean"] == pytest.approx(0.1)


def test_sign_count_ignores_roundoff():
    eps = np.finfo(float).eps
    counts = directions([eps, -eps, 1e-12, -1e-12, 0, 0.01, 1e-11, -0.11])
    assert counts == {"positive": 2, "negative": 1, "numerical_ties": 5}
    with pytest.raises(ValueError, match="Nonfinite"):
        directions([np.nan])


def test_phase_conventions():
    x = np.arange(100) * TAU / 100
    assert orientation(0.22 - x, x) == -1
    assert orientation(x - 0.44, x) == 1
    y = 5 + 2 * np.cos(x - 2.1)
    peak, amplitude = harmonic_fit(x, y)
    assert np.isclose(peak, 2.1) and np.isclose(amplitude, 2)
    assert np.isclose(wrap(TAU - 0.12), -0.12)
    assert phase_diagnostics(x)["largest_gap_rad"] == pytest.approx(TAU / len(x))
    assert phase_diagnostics([0, 0, 1, 1])["tie_fraction"] == 0.5


def test_reference_distance_correlation():
    def center(x):
        d = cdist(x, x)
        return d - d.mean(0) - d.mean(1, keepdims=True) + d.mean()

    rng = np.random.default_rng(71)
    angle = rng.uniform(0, TAU, 63)
    arc = rng.normal(size=63)
    a, b = center(np.column_stack([np.cos(angle), np.sin(angle)])), center(arc[:, None])
    direct = np.sqrt((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    assert distance_correlation(angle, arc, block=11) == pytest.approx(direct)
    assert distance_correlation(-angle + 1.2, arc, block=200) == pytest.approx(direct)


def test_cross_fit_ridge():
    rng = np.random.default_rng(74)
    x = rng.normal(size=(93, 12))
    x[:, 3] = 0
    y = np.column_stack((x[:, 0], x[:, 1], rng.normal(size=len(x))))
    folds = np.arange(len(x)) % 5
    error = np.zeros_like(y)
    baseline = np.zeros_like(y)
    for fold in np.unique(folds):
        te = folds == fold
        tr = ~te
        sd = x[tr].std(0)
        z = (x - x[tr].mean(0)) / np.where(sd > 1e-12, sd, 1)
        baseline[te] = y[te] - y[tr].mean(0)
        model = Ridge(alpha=int(tr.sum())).fit(z[tr], y[tr])
        error[te] = y[te] - model.predict(z[te])
    actual = ridge_readout(x, [y[:, 0], y[:, 1:]], folds)
    for idx, block in enumerate(([0], [1, 2])):
        assert actual[idx] == pytest.approx(1 - (error[:, block] ** 2).sum() / (baseline[:, block] ** 2).sum())


def test_score_scale():
    d = 2 * np.sqrt(3)
    assert diameter_score([], d) == 0
    assert diameter_score([1, 0.4, 0.2], d) == pytest.approx(0.25)
    assert diameter_score([2, 0.8, 0.4], 2 * d) == pytest.approx(0.25)


def test_triplets_global_reversal_and_ties():
    a = np.arange(11) * TAU / 11
    assert triplet_score(a) == 1
    assert triplet_score(4.8 - a) == 1
    assert triplet_score(np.roll(a, 3)) == 1
    b = a.copy()
    b[[4, 5]] = a[[5, 4]]
    assert triplet_score(b) == pytest.approx(1 - 9 / 165)
    b[4] = b[5]
    assert triplet_score(b) == pytest.approx(1 - 4.5 / 165)
    assert triplet_score([0, 1, TAU]) == 0.5
    with pytest.raises(ValueError):
        triplet_score([0, 1, np.nan])


def test_shared_permutation_matches_brute_force():
    means = np.array([[0, 1, 2, 3, 4], [1.5, 1.5, 0.3, 1.7, 0.6], [5, 4, 3, 2, 1]])
    perms = np.array(list(permutations(range(5))))
    signs = triplet_signs(np.argsort(perms) * TAU / 5)
    r = stage_test(means, signs)
    brute = np.array([triplet_score(means[:, p]).mean() for p in perms])
    obs = triplet_score(means).mean()
    assert np.isclose(r["agreement"], obs)
    assert np.isclose(r["null_mean"], brute.mean())
    assert r["null_ge"] == np.sum(brute >= obs - 1e-10)
    assert np.isclose(r["p"], (1 + r["null_ge"]) / 121)
    # A single global reversal gives a positive null offset.
    assert r["null_mean"] > 0.5


def test_reproducible_inference():
    assert np.array_equal(permutation_signs(permutations=50), permutation_signs(permutations=50))
    v = [0.021, 0.1, 0.7, 0.5, 0.0003]
    assert np.allclose(holm(v), multipletests(v, method="holm")[1])
    assert bootstrap_means(np.ones(20)) == {"n": 20, "mean": 1, "lower": 1, "upper": 1}
