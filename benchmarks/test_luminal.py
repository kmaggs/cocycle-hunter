"""Checks for the paired cohort sampler, frozen-rank omissions and independent readouts."""

import numpy as np
import pandas as pd

from .luminal import TYPES, paired_draw, population
from .luminal_results import contrast
from .phase_metrics import TAU, harmonic_gain
from .prostate import labels
from .recheck import crossvalidate, stage_triples
from .statistics import triplet_score
from .test_prostate import annotations


def test_composition_selection():
    frame = annotations(11)
    groups = sorted(labels(frame).batchID.unique())
    extra = [(f"{k}_id-{j + 50}", k, TYPES[1 + (j % 2)]) for k in groups[1:] for j in range(9)]
    extra.extend(
        [(groups[0] + "_id-basal", groups[0], "Epi_Basal_1"), ("T00_Unsorted_2_id-x", "T00_Unsorted_2", TYPES[2])]
    )
    data = population(pd.concat([frame, pd.DataFrame(extra, columns=frame.columns)]))
    assert set(data.predType) == set(TYPES) and len(data) == 22 * 11 + 1 + 21 * 9
    a, b, summary = paired_draw(data, 49001, n=9)
    c, d, again = paired_draw(data, 49001, n=9)
    assert summary == again and np.array_equal(a, c) and np.array_equal(b, d)
    old = data.iloc[a]
    new = data.iloc[b]
    assert (old.subtype == 1).all() and set(new.subtype) == {1, 2, 3}
    assert np.array_equal(old.batchID, new.batchID)
    assert np.array_equal(a == b, new.subtype == 1)
    assert sum(k["exchanged"] for k in summary) == np.sum(a != b)
    assert all(k["selected_l1"] + k["selected_l2"] + k["selected_l3"] == 9 for k in summary)
    assert len(set(b)) == 22 * 9


def test_no_exchange_when_only_l1():
    raw = annotations(5)
    frame = population(raw.loc[raw.predType == TYPES[0]])
    a, b, summary = paired_draw(frame, 49002, n=5)
    assert all(k["exchanged"] == 0 for k in summary)
    assert np.array_equal(a, b)


def test_common_cells_and_fixed_spacing():
    rng = np.random.default_rng(2)
    stage = np.repeat(np.arange(11), 10)
    phi = stage / 11 * TAU + rng.normal(0, 0.06, len(stage))
    mask = np.arange(len(stage)) % 4 != 0
    a = contrast(phi, -phi, stage, mask)
    assert np.isclose(a["delta"], 0)
    assert np.isclose(a["shared_rank_agreement"], 1)
    assert np.isclose(a["return_delta"], 0)
    assert np.isclose(a["native_delta"], 0)
    assert np.isclose(a["native_return_delta"], 0)
    b = contrast(phi, phi * 1.7, stage, mask, linear=True)
    assert np.isclose(b["shared_abs_spearman"], 1)
    assert "return_l1" not in b and "native_l1" not in b
    theta = rng.normal(size=len(stage))
    exact = contrast(phi, theta, stage, mask)
    # Explicitly take ranks over all cells before restricting to retained rows.
    u = np.argsort(np.argsort(theta % TAU)) * TAU / len(stage)
    assert exact["pooled_shared"] == stage_triples(u[mask], stage[mask])
    assert exact["native_pooled"] == stage_triples(theta, stage)
    assert np.isclose(
        exact["native_omission_delta"], stage_triples(theta[mask], stage[mask]) - stage_triples(theta, stage)
    )


def test_equal_ranks_do_not_imply_equal_native_return():
    stage = np.repeat(np.arange(11), 10)
    angle = 0.2 + np.arange(len(stage)) / len(stage) * 5.8
    both = contrast(angle, angle / 20, stage, np.ones(len(stage), dtype=bool))
    assert np.isclose(both["delta"], 0) and np.isclose(both["return_delta"], 0)
    assert np.isclose(both["native_delta"], 0)
    assert both["native_return_l1"] > 0 > both["native_return_pooled"]


def test_distinct_formulations_of_triplets_and_gain():
    rng = np.random.default_rng(50)
    stage = np.arange(11)
    for _ in range(15):
        pos = rng.uniform(-np.pi, np.pi, len(stage))
        pos[1] = pos[3]
        assert np.isclose(triplet_score(pos), stage_triples(pos, stage))
    groups = np.arange(85) % 5
    y = rng.standard_normal((85, 4))
    z = rng.standard_normal(85)
    phi = rng.uniform(0, TAU, 85)
    actual = crossvalidate(y, np.c_[np.ones(85), z], phi, groups)
    expected = [harmonic_gain(phi, x, groups, covariates=z[:, None]) for x in y.T]
    np.testing.assert_allclose(actual, expected, atol=1e-12)
