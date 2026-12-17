"""Validate the first regeneration display independently of the embedding implementation."""

import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .androgen_views import STEMS, camera, examples, interactive, load
from .storage import HERE


def test_displayed_diffusion_walk():
    for stem, g in zip(STEMS, (94, 29), strict=True):
        d, info = load(stem)
        assert info["genes"] == g == len(set(d["genes"]))
        assert np.bincount(d["stage"] * 2 + d["library"] - 1).tolist() == [50] * 22
        xyz = d["pca"]
        n = len(xyz)
        # Form a union graph without the package's distance matrix.
        dist, cols = cKDTree(xyz).query(xyz, k=12)
        assert np.all(dist[:, 11] > dist[:, 10])
        src = np.repeat(np.arange(n), 10)
        dest = cols[:, 1:11].ravel()
        edges = csr_matrix((np.ones_like(src), (src, dest)), shape=(n, n))
        adj = edges.maximum(edges.T)
        assert connected_components(adj, directed=False, return_labels=False) == 1
        assert adj.nnz == info["graph"]["edges"] * 2
        deg = np.asarray(adj.sum(1)).ravel()
        mode = d["diffusion"]
        lam = 1 - np.asarray(info["graph"]["eigenvalues"][1:4])
        # Random walk and scale at t=1, including normalization of right eigenvectors.
        np.testing.assert_allclose((adj @ mode) / deg[:, None], mode * lam, atol=1e-12)
        gram = np.einsum("ni,n,nj->ij", mode, deg, mode)
        np.testing.assert_allclose(gram, np.diag(lam**2), atol=1e-11)
        np.testing.assert_allclose(deg @ mode, 0, atol=1e-10)
        np.testing.assert_allclose(
            xyz.var(0) / xyz.var(0)[0], np.asarray(info["explained"]) / info["explained"][0], rtol=1e-12
        )


def test_regeneration_payload(tmp_path):
    public = HERE / "output/androgen.html"
    out = tmp_path / "androgen.html"
    interactive(examples(), out)
    assert out.read_bytes() == public.read_bytes()
    raw = public.read_text().split('id="data">')[1].split("</script>")[0]
    viewer = json.loads(raw)
    assert len(viewer["colors"]) == len(viewer["labels"]) == len(viewer["dark"]) == 11
    for case, stem in zip(viewer["examples"], STEMS, strict=True):
        d, info = load(stem)
        assert viewer["labels"] == info["stages"]
        assert case["cohort"] == "L1"
        assert case["stage"] == d["stage"].tolist()
        assert case["library"] == d["library"].tolist()
        for k in ("pca", "diffusion"):
            np.testing.assert_allclose(case[k], d[k], atol=0, rtol=6e-9)
    for view in [(-23, 31), (0, 90), (0, 0), (90, 0)]:
        matrix = camera(*view)
        np.testing.assert_allclose(matrix @ matrix.T, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(np.linalg.det(matrix), 1, atol=1e-14)
    np.testing.assert_allclose(camera(0, 90), np.eye(3), atol=1e-14)
