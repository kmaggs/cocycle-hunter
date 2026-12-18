"""Small deterministic checks independent of the large simulation archives."""

import numpy as np
import pytest
from ripser import ripser
from scipy.spatial.distance import cdist, pdist, squareform

from ..phase_metrics import circular_agreement
from ..statistics import diameter_score
from . import low_memory
from .confirmation import geometries
from .fit import fit
from .geometry import prepare
from .graphs import walk
from .local import move
from .projections import directions
from .records import verify_scores
from .ring import diagram, pvalue
from .tables import rate
from .variants import dtm_weights, gene_transform


def test_normal_update_matches_explicit_local_fit():
    original = np.random.default_rng(321).normal(size=(45, 3))
    distances = cdist(original, original)
    moved = move(original, 12, 1)
    averaged = move(original, 12, 1, dimensions=0)
    for i, x in enumerate(original):
        order = np.argsort(distances[i])[1:13]
        others = original[order]
        w = np.exp(-0.5 * (distances[i, order] / distances[i, order[-1]]) ** 2)
        mean = np.average(others, axis=0, weights=w)
        u = np.linalg.svd(np.sqrt(w[:, None]) * (others - mean), full_matrices=False)[2][0]
        shift = (mean - x) * 0.5
        np.testing.assert_allclose(averaged[i], x + shift, atol=1e-13)
        np.testing.assert_allclose(moved[i], x + shift - u * (u @ shift), atol=1e-13)
        np.testing.assert_allclose((moved[i] - x) @ u, 0, atol=1e-13)
    np.testing.assert_allclose(move(original, 12, 2), move(moved, 12, 1))
    with pytest.raises(ValueError):
        move(np.zeros((10, 3)), 3, 1)


def test_count_residuals_follow_moment_formula():
    a = np.random.default_rng(88011).negative_binomial(2, 0.47, (85, 8))
    s = np.prod(1 + a.astype(float), axis=1) ** (1 / a.shape[1])
    mean = np.outer(s / s.sum(), a.sum(0))
    excess = np.sum((a - mean) ** 2 - mean, axis=0)
    dispersion = np.maximum(excess / np.sum(mean * mean, axis=0), 0)
    residual = (a - mean) / np.sqrt(mean + dispersion * mean**2)
    np.testing.assert_allclose(gene_transform(a, "robustnb"), residual, atol=1e-12)


def test_paired_geometry_optimization_does_not_change_fit():
    counts = np.random.default_rng(732).negative_binomial(1, 0.42, (203, 51)).astype(np.int32)
    for method, points in geometries(counts):
        np.testing.assert_array_equal(points, prepare(counts, method)[0])
    d, _ = prepare(counts, "gene_robustnb_diff_binary_20_8_24")
    z, _ = prepare(counts, "gene_robustnb_diff_binary_20_8_24_first3")
    np.testing.assert_allclose(np.sum(d * d), np.sum(z * z))
    np.testing.assert_allclose(z / z.std(), d[:, :3] / d[:, :3].std(), atol=1e-10)


def test_graph_and_weighted_filtration():
    x = np.random.default_rng(88).normal(size=(77, 3))
    graph, degree = walk(x, 10, "binary")
    assert (graph - graph.T).nnz == 0 and degree.min() >= 10
    assert not graph.diagonal().any()
    distances = cdist(x, x)
    weights = np.sqrt(np.mean(np.sort(distances, axis=1)[:, :7] ** 2, axis=1))
    h = dtm_weights(x, 7)
    for i, j in ((1, 3), (18, 33), (63, 12)):
        assert h[i, j] == pytest.approx(max(2 * weights[i], 2 * weights[j], distances[i, j] + weights[i] + weights[j]))
    assert np.all(np.diag(h) == 0)


@pytest.mark.parametrize("n", [5, 32, 63, 64, 65, 105, 129, 193])
@pytest.mark.parametrize("dims", [2, 3, 24])
def test_h1_equivalence(n, dims):
    rng = np.random.default_rng([451, n, dims])
    for xyz in (rng.normal(size=(n, dims)), rng.integers(0, 8, size=(n, dims)).astype(float)):
        h, diameter = low_memory.diagram(xyz)
        ref, scale = diagram(xyz, check=True)
        np.testing.assert_array_equal(h, ref)
        assert diameter == scale
        np.testing.assert_array_equal(h, low_memory.intervals(squareform(pdist(xyz)))[0])


def test_cochain_and_circular_coordinate():
    rng = np.random.default_rng(713)
    theta = np.linspace(0, 2 * np.pi, 112, endpoint=False)
    x = np.c_[np.cos(theta), np.sin(theta), rng.normal(0, 0.014, len(theta))]
    result = low_memory.top_class(x)
    assert result is not None
    reference = ripser(x, coeff=3, do_cocycles=True)

    def cocycle(r):
        h = r["dgms"][1]
        i = np.argmax(h[:, 1] - h[:, 0])
        c = r["cocycles"][1][i]
        return {tuple(row[:2]): row[2] % 3 for row in c if np.linalg.norm(x[row[0]] - x[row[1]]) <= h[i].mean()}

    assert cocycle(result) == cocycle(reference)
    a = fit(x, use_reduction=True)
    b = fit(x)
    assert a["engine"] == "lune"
    assert circular_agreement(a["phase"], b["phase"], ranks=False) > 1 - 1e-10
    assert circular_agreement(a["phase"], theta, ranks=False) > 0.99
    squares = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], float)
    assert low_memory.top_class(np.vstack((squares, squares + np.array([3, 0])))) is None
    with pytest.raises(ValueError):
        low_memory.intervals(np.ones((12, 12)))


def test_scores_rebuilt_from_archives_and_inclusive_boundary():
    scores = np.r_[2.0, np.full(4, 2.0), np.ones(95)]
    assert pvalue(scores) == 0.05
    scores[5] = 2.0
    assert pvalue(scores) == 0.06
    with pytest.raises(ValueError):
        pvalue(scores[:-1])
    with pytest.raises(ValueError):
        pvalue(np.full(100, np.nan))
    small = {
        "diameters": np.array([3.0, 3.0]),
        "offsets": np.array([0, 2, 2]),
        "h1": np.array([[1.0, 2.0], [1.0, 1.5]]),
        "scores": np.array([diameter_score([0.5, 1.0], 3.0), 0.0]),
    }
    np.testing.assert_array_equal(verify_scores(small, 2)[0], small["scores"])
    small["scores"][1] = 1.0
    with pytest.raises(AssertionError):
        verify_scores(small, 2)
    assert rate(0, 20)["wilson_upper"] == pytest.approx(0.161125158)
    assert rate(100, 100)["wilson_lower"] < 1


def test_unsupervised_pair():
    t = np.linspace(0, 2 * np.pi, 213, endpoint=False)
    x = np.c_[np.linspace(-5, 5, len(t)), np.sin(t), np.cos(t)]
    tag, pair, a = list(directions(x))[-1]
    assert (tag, pair) == ("radius", "23")
    assert circular_agreement(a, t, ranks=False) > 1 - 1e-12


def test_paired_detection_by_draw_is_independent_of_row_order():
    from .tables import ring_pairs

    records = []
    for seed, (reference, candidate) in enumerate(((1, 0), (1, 1), (0, 1), (0, 0), (0, 1))):
        for name, status in (("mean", reference), ("local", candidate)):
            records.append(
                {
                    "split": "confirmation",
                    "seed": seed,
                    "cells": 600,
                    "panel": "mixed",
                    "genes": 300,
                    "method": name,
                    "positive": status,
                }
            )
    (result,) = ring_pairs(records[::2] + records[::-2], baseline="mean")
    assert (result["method"], result["reference"]) == ("local", "mean")
    assert [result[x] for x in ("both", "base_only", "method_only", "neither")] == [1, 1, 2, 1]
    assert result["mean"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        list(ring_pairs(records[:-1], baseline="mean"))


def test_panel_and_phase_names_agree():
    from . import confirmation, empirical, fresh
    from .plan import scheduled

    assert set(empirical.LABELS) == set(fresh.PANELS)
    assert list(empirical.COLUMNS) == ["base", confirmation.STRONG]
    fits = list(scheduled())
    assert len(set(fits)) == len(fits)
    assert not set(fresh.DRAWS).intersection(seed for seed, _, _ in fits)
