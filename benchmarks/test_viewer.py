"""The display preserves global orientation and all 165 decisions, including ties."""

from itertools import combinations

import numpy as np
import pytest

from .viewer import INSERT, describe, render


def test_display_rotation_and_reflection():
    labels = np.repeat(np.arange(11), 100)
    phase = labels * 2 * np.pi / 11
    expected = describe(phase, labels)
    assert expected["correct"] == 165 and expected["triples"] == "+" * 165
    assert expected["return"] > 0
    for alternative in (0.71 - phase, phase + 0.35):
        compared = describe(alternative, labels)
        assert compared["triples"] == expected["triples"]
        for key in ("angle", "strength", "return", "correct"):
            np.testing.assert_allclose(compared[key], expected[key], atol=1e-12)
    assert INSERT not in render({"unit_test": 0})


def test_display_one_reversal_and_ties():
    labels = np.repeat(np.arange(11), 100)
    order = np.arange(11, dtype=float)
    order[[2, 3]] = order[[3, 2]]
    result = describe(order[labels] / 2, labels)
    assert result["correct"] == 156
    assert result["triples"].count("-") == 9
    order[2] = order[3]
    tied = describe(order[labels] / 2, labels)
    triples = list(combinations(range(11), 3))
    assert tied["correct"] == 160.5
    assert [i for i, x in zip(triples, tied["triples"]) if x == "="] == [i for i in triples if 2 in i and 3 in i]
    with pytest.raises(ValueError, match="stage balance"):
        describe(order[labels[1:]] / 2, labels[1:])
