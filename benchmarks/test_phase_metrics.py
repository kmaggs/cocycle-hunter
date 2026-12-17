import numpy as np
import pytest

from .phase_metrics import circular_agreement, harmonic_gain, order_to_phase, rank_phase


def test_permutation_is_inverted_to_cell_order():
    phase = order_to_phase([2, 0, 3, 1])
    np.testing.assert_allclose(phase, np.pi / 2 * np.array([1, 3, 0, 2]))


@pytest.mark.parametrize("order", [[0, 1, 1], [1, 2, 3], [0.0, 1.5, 2.0], [[0, 1, 2]]])
def test_invalid_orders(order):
    with pytest.raises(ValueError):
        order_to_phase(order)


@pytest.mark.parametrize("ranks", [True, False])
def test_rotation_and_reflection(ranks):
    angles = np.array([0.8, 0.5, 4.1, 5.1, 2.7, 0.3])
    for sign in (-1, 1):
        assert circular_agreement(angles, 1.3 + sign * angles, ranks=ranks) == pytest.approx(1)


def test_order_is_distinct_from_spacing():
    x = np.arange(50) / 50
    assert circular_agreement(2 * np.pi * x, 2 * np.pi * x**3) == pytest.approx(1)
    assert circular_agreement(2 * np.pi * x, 2 * np.pi * x**3, ranks=False) < 0.9
    assert rank_phase([0, 1, 1, 2])[1] == rank_phase([0, 1, 1, 2])[2]


def test_unrelated_order():
    x = np.arange(101) * 2 * np.pi / 101
    assert circular_agreement(x, 7 * x) < 0.01


@pytest.mark.parametrize("estimate", [[0, 0, 2 * np.pi], [1, np.nan, 2], [0, 1, 2, 3]])
def test_unscorable_angles(estimate):
    with pytest.raises(ValueError):
        circular_agreement(estimate, [0, 1, 2])


def test_gain_conditions_on_covariates_and_is_orientation_invariant():
    rng = np.random.default_rng(56)
    angle = rng.uniform(0, 2 * np.pi, 100)
    depth = rng.normal(size=(100, 1))
    folds = np.arange(100) % 5
    y = 10 * depth[:, 0] + np.cos(angle - 0.2)
    assert harmonic_gain(1.4 - angle, y, folds, covariates=depth) == pytest.approx(1)
    assert harmonic_gain(angle, y, folds) < 0.2


def test_gain_retains_negative_values():
    angle = np.tile(np.arange(20) / 20 * 2 * np.pi, 2)
    folds = np.repeat([0, 1], 20)
    y = np.sin(angle) * (1 - 2 * folds)
    assert harmonic_gain(angle, y, folds) == pytest.approx(-3)


def test_degenerate_regressions():
    x = np.arange(20)
    with pytest.raises(ValueError, match="Baseline"):
        harmonic_gain(x, np.ones(20), x % 2)
    with pytest.raises(ValueError, match="Rank-deficient"):
        harmonic_gain(x, x, x % 2, covariates=np.ones((20, 1)))
    with pytest.raises(ValueError, match="two folds"):
        harmonic_gain(x, x, np.zeros(20, dtype=int))
