"""Numerical replay should handle the arbitrary origin and direction of a phase estimate."""

import numpy as np
import pytest

from .backend import combinations, compare


def test_backend_design():
    jobs = list(combinations())
    assert len(jobs) == len(set(jobs)) == 460
    assert sum(cohort == "luminal" for cohort, *_ in jobs) == 80
    assert {m for *_, m in jobs} == {"chunter", "pca"}


def test_backend_orientation_and_spacing():
    a = np.arange(37) * (2 * np.pi / 37)
    record = compare(a, (0.7 - a) % (2 * np.pi), np.array([1.0, 0.6]), np.array([1.1, 0.6]))
    assert record["rank_agreement"] == pytest.approx(1)
    assert record["max_error_rad"] < 1e-14
    assert record["h1_gap_openblas"] == pytest.approx(0.5)
    assert not record["h1_identical"]
    concentrated = compare(a, a / 50)
    assert concentrated["rank_agreement"] == pytest.approx(1)
    assert concentrated["r_openblas"] > 0.99
    assert concentrated["native_agreement"] < 0.1
    with pytest.raises(ValueError, match="lifetimes"):
        compare(a, a, np.array([0.7, 0.9]), np.array([0.9, 0.7]))
