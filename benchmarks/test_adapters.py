"""Small integration checks. The campaign never uses these test arrays as observations."""

import importlib.util

import numpy as np
import pytest

from . import fitters, storage
from .phase_metrics import TAU, order_to_phase


def toy_counts():
    rng = np.random.default_rng(93812)
    return rng.poisson(2, (136, 42)), rng.poisson(0.7, (136, 42))


def test_no_labels_in_fit_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "INPUTS", tmp_path)
    S, U = toy_counts()
    S[17, :] = 0
    S[:, 3] = 0
    n, g = S.shape
    storage.save_task("toy", S, U=U, ids=np.arange(n), genes=np.arange(g), cell_info={"stage": np.arange(n) % 11})
    with np.load(tmp_path / "toy.npz") as f, np.load(tmp_path / "toy.truth.npz") as t:
        assert set(f.files) == {"S", "U", "depth", "prior"}
        assert list(t["excluded_ids"]) == ["17"]
        assert list(t["excluded_genes"]) == ["3"]
        ids, genes = t["ids"].astype(int), t["genes"].astype(int)
        assert np.array_equal(ids % 11, t["stage"])
        assert np.array_equal(U[ids][:, genes], f["U"])
        assert np.array_equal(S[ids][:, genes], f["S"])
        assert np.array_equal(f["S"].sum(1), f["depth"])
    with pytest.raises(ValueError, match="integer counts"):
        storage.save_task("toy", S + 0.5, ids=np.arange(n), genes=np.arange(g))


@pytest.mark.parametrize("n_pc", [2, 3])
def test_chunter_high_level_agrees(n_pc):
    import anndata

    import chunter

    angle = np.arange(96) * TAU / 96
    pcs = np.column_stack((np.sin(angle), np.cos(angle), 0.2 * np.sin(angle * 2)))[:, :n_pc]
    obj = anndata.AnnData(np.ones((len(pcs), 5)))
    obj.obsm["X_pca"] = pcs
    chunter.circular(obj, comp=list(range(n_pc)))
    assert np.allclose(fitters.chunter(pcs)["phase"], obj.obs["coords"].values * TAU, atol=1e-11)


@pytest.mark.skipif(importlib.util.find_spec("velocycle") is None, reason="Install the benchmark packages")
def test_release_phase_model_matches_single_matrix():
    S, U = toy_counts()
    prior = np.arange(S.shape[1]) % 2 == 0
    args = (S, S.sum(1), prior, 12778)
    a = fitters.velocycle(*args, steps=10, U=U, rotate_prior=True)
    b = fitters.velocycle(*args, steps=10, rotate_prior=True)
    assert len(a["losses"]) == 10
    for name in a:
        assert np.array_equal(a[name], b[name])


@pytest.mark.skipif(importlib.util.find_spec("scPrisma") is None, reason="Install the benchmark packages")
def test_native_permutations_and_worker_seeds():
    from .prisma_numpy import fit_numpy

    S, _ = toy_counts()
    for fit in (fitters.scprisma, fit_numpy):
        first = fit(S, S.sum(1), 1500)
        fit(S, S.sum(1), 1501)
        again = fit(S, S.sum(1), 1500)
        assert np.array_equal(order_to_phase(first["order"]), first["phase"])
        for k in first:
            assert np.array_equal(first[k], again[k])
