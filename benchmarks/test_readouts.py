"""Known-answer tests use constructed arrays only. They never write campaign data."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from .exact_test import exact
from .fibroblasts import expand_aliases
from .markers import anchor_direction, marker_errors
from .phase_metrics import TAU, harmonic_gain, rank_phase
from .regeneration import overlap_agreement, stage_readout
from .statistics import harmonic_fit, triplet_signs, wrap
from .synthetic_scores import reference_peaks, residuals
from .verify_release import check_marker_errors


def test_marker_error_evidence():
    rng = np.random.default_rng(276)
    groups = np.arange(87) % 5
    depth = rng.integers(500, 3000, size=len(groups))
    angles = rng.uniform(-3, 3, size=len(groups))
    genes = ["a", "b"]
    counts = rng.poisson(4, size=(len(groups), len(genes)))
    truth = {"validation_s": counts, "folds": groups}
    evidence = []
    summary = []
    for method, phi in [("u", angles), ("v", rng.permutation(angles))]:
        evidence.extend(marker_errors(genes, depth, truth, method, phi))
        for name, y in zip(genes, counts.T, strict=True):
            target = np.log1p(10000 * y / depth)
            score = harmonic_gain(rank_phase(phi), target, groups, covariates=np.log(depth)[:, None])
            summary.append({"gene": name, "cells": len(groups), "method": method, "gain_s": score})
    errors = pd.DataFrame(evidence).assign(panel="cap", task="example")
    markers = pd.DataFrame(summary).assign(panel="cap", task="example", scale="rank", adjustment="depth")
    tables = {"marker_errors": errors, "markers": markers}
    check_marker_errors(tables, {"example__folds": groups})
    errors.loc[0, "depth_phase_sse"] += 1
    with pytest.raises(ValueError, match="spliced gain"):
        check_marker_errors(tables, {"example__folds": groups})


def test_exhaustive_matches_unreduced_permutations():
    rng = np.random.default_rng(4983)
    for k in (3, 4, 6):
        angles = rng.uniform(-4, 4, (3, 4, k))
        angles[2, 1, :2] = 0
        angles[0, 0, 1] = angles[0, 0, 3 % k]
        signs = triplet_signs(angles)
        observed, histogram = exact(signs, k)
        brute = np.zeros_like(histogram)
        for perm in permutations(range(k)):
            value = np.abs(triplet_signs(angles[:, :, perm]).sum(-1)).sum(-1)
            brute[np.arange(len(brute)), value] += 1
        assert np.array_equal(histogram * (2 * k), brute)
        assert np.array_equal(observed, np.abs(signs.sum(-1)).sum(-1))


def test_time_course_known_path_and_direction():
    stage = np.repeat(np.arange(11), 12)
    lib = np.tile(np.repeat([1, 2], 6), 11)
    truth = {"stage": stage, "library": lib}
    theta = TAU * stage / 11
    y, details, _ = stage_readout(truth, "chunter", theta, "rank", 543, 40)
    z, _, _ = stage_readout(truth, "chunter", 0.22 - theta, "rank", 543, 40)
    assert y["triplets"] == z["triplets"] == y["series_1"] == y["series_2"] == 1.0
    assert y["contrast"] == pytest.approx(3 * TAU / 11)
    assert y["contrast"] == pytest.approx(z["contrast"])
    assert y["circular_variance"] == pytest.approx(0)
    assert y["bootstrap_p025"] == 1
    assert len(details) == 11
    u, _, _ = stage_readout(truth, "pc1", stage, "rank", 543, 40)
    assert "contrast" not in u and "circular_variance" not in u
    assert u["linear_contrast"] < 0
    assert u["triplets"] == 1.0
    with pytest.raises(ValueError):
        stage_readout(truth, "pc1", stage, "native", 543, 40)


def test_refit_alignment_by_stable_id():
    rng = np.random.default_rng(2352)
    ids = rng.permutation(300)
    x = TAU * np.arange(300) / 300
    pairs = overlap_agreement({1: (ids[:200], x[:200]), 2: (ids[299:89:-1], -x[299:89:-1] + 1.32)})
    assert pairs[0]["overlap"] == 110
    assert pairs[0]["agreement"] == pytest.approx(1)


def test_marker_orientation_does_not_use_validation_peaks():
    theta = TAU * np.arange(400) / 400
    targets = np.repeat([0.25, 2.2], 4)
    y = np.exp(1 + 0.7 * np.cos(theta[:, None] - targets))
    depth = np.full(len(theta), 10000)
    g = anchor_direction(theta, y, depth, None)
    h = anchor_direction(2.7 - theta, y, depth, None)
    assert g["direction"] == 1 and h["direction"] == -1
    assert g["leave_one_agreement"] == h["leave_one_agreement"] == 1
    spliced = np.cos(theta - 0.06)
    unspliced = np.cos(theta + 0.10)
    for t, info in ((theta, g), (2.7 - theta, h)):
        s, _ = harmonic_fit(t, spliced)
        u, _ = harmonic_fit(t, unspliced)
        assert info["direction"] * wrap(s - u) == pytest.approx(0.16)
    assert expand_aliases({"PIMREG", "HN1"}) == {"PIMREG", "JPT1", "FAM64A", "HN1"}


def test_gene_peaks_match_complete_periods_after_shuffling():
    t = np.random.default_rng(36).permutation(40)
    angle = TAU * (t % 20) / 20
    peak = np.array([0, 0.25, 0.60, 0.85]) * TAU
    y = np.cos(angle[:, None] - peak)
    truth = {"ids": t.astype(str), "phase": angle, "noiseless": y}
    assert np.allclose(wrap(reference_peaks(truth, [0, 20, 40]) - peak), 0)
    with pytest.raises(ValueError):
        reference_peaks(truth, [0, 20, 41])
    assert np.allclose(residuals(y, angle), 0, atol=1e-10)
