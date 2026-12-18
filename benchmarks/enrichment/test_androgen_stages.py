"""Check saved all-stage androgen fits against their design and recompute the readouts."""

import json
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

from ..prostate import gene_symbols
from ..statistics import diameter_score
from ..storage import sha256
from .androgen import DRAWS
from .androgen_grid import ARCHIVED
from .androgen_phase import key_for
from .androgen_single import SINGLE
from .androgen_stages import EARLY, OUT, PANELS, SIZES, B, randomize
from .androgen_summary import KEY


def test_design():
    meta = json.loads((OUT / "inputs.json").read_text())
    assert meta["design"] == sha256(OUT / "design.npz")
    assert meta["max_error_vs_magic_api"] < 1e-6
    assert (meta["graph_cells"], meta["graph_features"]) == (17444, 2359)
    with np.load(OUT / "design.npz") as g, np.load(EARLY / "geometry.npz") as early:
        np.testing.assert_array_equal(g["draws"], DRAWS)
        all_genes, subset, _ = gene_symbols()
        names = g["genes"]
        assert names.size == np.unique(names).size == 12982
        assert g["hvg"].sum() == 2257
        assert set(names[g["genes29"][0]]) == set(subset)
        np.testing.assert_array_equal(g["genes93"][0], np.flatnonzero(np.isin(names, all_genes)))
        for k in ["s_genes", "g2m_genes"]:
            np.testing.assert_array_equal(g[k], early[k])
            assert set(g[k]).isdisjoint(set(names[g["genes93"][0]]) | set(names[g["hvg"]]))
        expected = randomize(g["strata"], g["genes93"][0], g["hvg"])
        for p in PANELS:
            key = f"genes{p}"
            x = g[key]
            np.testing.assert_array_equal(expected[key], x)
            assert np.unique(x, axis=0).shape == (B + 1, p)
            assert np.all(np.diff(x, axis=1) > 0)
            for panel in x:
                assert g["hvg"][panel].sum() == 29
                np.testing.assert_array_equal(np.sort(g["strata"][panel]), np.sort(g["strata"][x[0]]))
        for small, large in zip(g["genes29"], g["genes93"], strict=True):
            np.testing.assert_array_equal(small, large[g["hvg"][large]])
        rows = g["rows"]
        assert rows.shape == (3, 4400) and np.all((rows >= 0) & (rows < 16813))
        np.testing.assert_array_equal(np.unique(rows)[g["pos"]], rows)
        for j in range(3):
            assert np.unique(rows[j]).size == 4400
            for n in SIZES:
                counts = np.bincount(g["stage"][j, :n] * 2 + g["library"][j, :n] - 1)
                np.testing.assert_array_equal(counts, np.repeat(n // 22, 22))
        # Shared cells must carry exactly the same metadata and marker values.
        for key in ("stage", "library", "subtype", "s", "g2m"):
            _, idx, inv = np.unique(rows.ravel(), return_index=True, return_inverse=True)
            np.testing.assert_array_equal(g[key].ravel(), g[key].ravel()[idx][inv])


@pytest.mark.parametrize(("p", "n"), list(product(PANELS, SIZES)))
@pytest.mark.parametrize("study", [ARCHIVED, SINGLE], ids=["archived", "single"])
def test_saved_diagrams_and_comparisons(study, p, n):
    scores = pd.read_csv(study.out / "scores.csv.gz", float_precision="round_trip")
    summary = pd.read_csv(study.out / "summary.csv", float_precision="round_trip")
    scores = scores[(scores.genes == p) & (scores.cells == n)]
    assert len(scores) == len(DRAWS) * len(study.pipes) * (B + 1)
    with np.load(study.out / "diagrams" / f"p{p}_{n}.npz") as z:
        assert len(z.files) == len(scores)
        for row in scores.itertuples():
            k = key_for(p, row.draw, n, row.pipeline) + f"_{row.control:03d}"
            h = z[k].astype(float)
            assert h.shape == (row.intervals, 2)
            life = h[:, 1] - h[:, 0]
            assert (life > 0).all() and np.isfinite(life).all()
            np.testing.assert_allclose(diameter_score(life, row.diameter), row.ring, atol=1e-14)
    for method in study.pipes:
        vals = scores[scores.pipeline == method].pivot(index="control", columns="draw", values="ring")
        assert vals.shape == (B + 1, 3) and not vals.isna().any().any()
        ranks = vals.median(axis=1)
        item = summary[(summary.genes == p) & (summary.cells == n) & (summary.pipeline == method)].iloc[0]
        k = (ranks.iloc[1:] >= ranks.loc[0]).sum()
        assert item.null_ge == k
        np.testing.assert_allclose(
            [item.ring, item.null_median, item.p_nominal], [ranks.loc[0], np.median(ranks.iloc[1:]), (1 + k) / (B + 1)]
        )


def independent_order(phase, stage, library, rank):
    """Enumerate the triples directly and give ties half weight."""
    use = np.isfinite(phase)
    x = phase[use]
    if rank:
        x = (rankdata(x) - 1) / len(x)
    results = []
    for lib in (0, 1, 2):
        y = np.exp(2j * np.pi * x)
        t = stage[use]
        ok = library[use] == lib if lib else np.ones(len(t), bool)
        a = np.array([np.angle(y[ok & (t == i)].mean()) for i in range(11)])
        votes = []
        for i, j, k in combinations(range(11), 3):
            d, e = (a[j] - a[i]) % (2 * np.pi), (a[k] - a[i]) % (2 * np.pi)
            votes.append(
                0.5
                if min(d, e, 2 * np.pi - d, 2 * np.pi - e, abs(d - e), 2 * np.pi - abs(d - e)) <= 1e-10
                else float(d < e)
            )
        if not lib:
            reverse = sum(votes) < 82.5
        score = np.mean(votes)
        results.append(1 - score if reverse else score)
    return results


def check_markers(x, g, j, n):
    frame = pd.DataFrame(x)
    for key in ["s", "g2m", "stage", "library"]:
        frame[key] = g[key][j, :n]
    frame = frame[frame.stage.isin((5, 6, 7))]
    v = frame[[0, 1, 2, "s", "g2m"]].to_numpy()
    groups = pd.get_dummies(frame.stage * 10 + frame.library, dtype=float).to_numpy()
    markers = v[:, 3:]
    base = markers - groups @ (np.linalg.pinv(groups) @ markers)
    matrix = np.column_stack([groups, v[:, :3]])
    resid = markers - matrix @ (np.linalg.pinv(matrix) @ markers)
    return 1 - (resid**2).sum(0) / (base**2).sum(0)


@pytest.mark.parametrize("study", [ARCHIVED, SINGLE], ids=["archived", "single"])
def test_cells_and_day_scores(study):
    frame = pd.read_csv(study.out / "cells.csv.gz", float_precision="round_trip")
    observed = pd.read_csv(study.out / "observed.csv", float_precision="round_trip")
    stages = pd.read_csv(study.out / "stages.csv", float_precision="round_trip")
    assert len(frame) == sum(SIZES) * len(DRAWS) * len(PANELS) * len(study.pipes)
    assert len(observed) == study.observed_count and len(stages) == study.observed_count * 66
    assert not observed.duplicated([*KEY, "draw"]).any()
    keyed = frame.groupby([*KEY, "draw"])
    with np.load(study.out / "geometry.npz") as z, np.load(OUT / "design.npz") as g:
        for row in observed.itertuples():
            p, n, d, pipe = row.genes, row.cells, row.draw, row.pipeline
            j = DRAWS.index(d)
            k = key_for(p, d, n, pipe)
            f = keyed.get_group((p, n, pipe, d))
            assert len(f) == f.row.nunique() == n
            for col in ["stage", "library", "subtype", "s", "g2m", "row"]:
                np.testing.assert_array_equal(f[col], g["rows" if col == "row" else col][j, :n])
            np.testing.assert_array_equal(f.coordinate, z[k + "_phase"])
            np.testing.assert_array_equal(f.supported, z[k + "_support"])
            np.testing.assert_array_equal(np.flatnonzero(f.on_trace), np.sort(z[k + "_trace"]))
            vals = check_markers(z[k + "_xyz"], g, j, n)
            np.testing.assert_allclose(vals, [row.s_r2, row.g2m_r2], atol=1e-12)
            assert np.isclose(vals.mean(), row.markers_r2)
            for scale in ("native", "rank"):
                expected = independent_order(
                    f.coordinate.to_numpy(), f.stage.to_numpy(), f.library.to_numpy(), scale == "rank"
                )
                np.testing.assert_allclose(
                    expected, [getattr(row, scale + suffix) for suffix in ("", "_lib1", "_lib2")], atol=1e-12
                )


@pytest.mark.parametrize("p", PANELS)
@pytest.mark.parametrize("study", [ARCHIVED, SINGLE], ids=["archived", "single"])
def test_coordinate_geometry(study, p):
    with np.load(study.out / "geometry.npz") as z:
        for d, n, pipe in product(DRAWS, SIZES, study.pipes):
            k = key_for(p, d, n, pipe)
            x, h, c, t, phase, u, mask = [
                z[k + "_" + s] for s in ("xyz", "h", "cocycle", "trace", "phase", "solution", "support")
            ]
            assert x.shape == (n, 3)
            np.testing.assert_array_equal(phase[mask], u[mask] % 1)
            assert np.isnan(phase[~mask]).all() and mask[t].all()
            i, j, a = c.T
            co = coo_matrix((a, (i, j)), shape=(n, n)).tocsr()
            assert (co - co.T)[t, np.roll(t, -1)].sum() % 3 != 0
            turn = np.angle(np.exp(2j * np.pi * np.diff(phase[np.r_[t, t[0]]]))).sum() / (2 * np.pi)
            assert np.isclose(abs(turn), 1) and np.isclose(turn, z[k + "_winding"])
            life = h[:, 1] - h[:, 0]
            b, e = h[life.argmax()]
            eps = z[k + "_eps"].item()
            assert eps == 0.5 * (b + e)
            lengths = np.linalg.norm(x[t] - x[np.roll(t, -1)], axis=1).astype(np.float32)
            assert lengths.max() == b
            y = pdist(x)
            assert np.isclose(y.max(), z[k + "_diameter"])
            np.testing.assert_allclose(diameter_score(life, y.max()), z[k + "_ring"])
            graph = squareform(y <= eps)
            components, labels = connected_components(graph, directed=False)
            assert components == z[k + "_components"].item()
            np.testing.assert_array_equal(mask, labels == labels[t[0]])
            # Confirm the solver graph is included in the single-precision filtration at the same level.
            # A dropped edge must have an alternative two-edge path at that distance.
            rounded = y.astype(np.float32).astype(float) <= eps
            assert np.all(rounded[y <= eps])
            if np.any(rounded != (y <= eps)):
                assert z[k + "_engine"].item() == "ripser"
                for i, j in np.argwhere(np.tril(squareform(rounded) & ~graph, -1)):
                    assert np.any(graph[i] & graph[j])


def test_signed_gaps_and_input():
    receipt = json.loads((OUT / "transformation.json").read_text())
    meta = json.loads((OUT / "inputs.json").read_text())
    assert receipt["archived_lum_raw"] == meta["inputs"]["lum_raw.h5ad"]
    assert receipt["max_abs_error_log2_10k"] < 1e-6 and receipt["luminal_max_abs_error_log1p_reuse"] < 1e-6
    with np.load(OUT / "design.npz") as g:
        assert receipt["sampled_rows"] == g["rows"].size
        assert receipt["unique_cells"] == np.unique(g["rows"]).size
    keys = [*KEY, "draw"]
    gaps = pd.read_csv(OUT / "angle_gaps.csv").set_index([*keys, "library"])
    observed = pd.read_csv(OUT / "observed.csv").set_index(keys)
    df = pd.read_csv(OUT / "cells.csv.gz", float_precision="round_trip")
    assert len(gaps) == 216 and gaps.index.is_unique
    for k, f in df[df.supported].groupby(keys):
        direction = observed.at[k, "native_sign"]
        for lib in [0, 1, 2]:
            subset = f[f.library == lib] if lib else f
            z = np.exp(2j * np.pi * subset.coordinate.to_numpy() * direction)
            means = [z[subset.stage.to_numpy() == stage].mean() for stage in [1, 2, 0, 10]]
            angles = np.angle(np.array(means[1::2]) / np.array(means[::2]), deg=True)
            np.testing.assert_allclose(gaps.loc[(*k, lib)].to_numpy(), angles, atol=1e-10)


@pytest.mark.parametrize("study", [ARCHIVED, SINGLE], ids=["archived", "single"])
def test_synthetic_smoother_replays_no_magic_clouds(study):
    """Starting after expression preprocessing and PC fitting, compare both implementations."""
    from ..pilot150.local import move as synthetic_move

    with np.load(study.out / "geometry.npz") as g:
        for p, d, n in product(PANELS, DRAWS, SIZES):
            before = g[key_for(p, d, n, "log") + "_xyz"]
            after = g[key_for(p, d, n, "local") + "_xyz"]
            replay = synthetic_move(before, n // 10, 6, dimensions=1)
            np.testing.assert_allclose(replay, after, atol=1e-10, rtol=1e-10)


def test_single_log_matched_panels():
    from ..geo_counts import COUNT_HASH
    from ..prostate import LABEL_HASH

    source = json.loads((SINGLE.out / "inputs.json").read_text())
    assert source["design"] == sha256(OUT / "design.npz")
    assert source["raw"] == COUNT_HASH and source["labels"] == LABEL_HASH
    assert source["abundance_hash"] == sha256(SINGLE.out / "abundance.npz")
    original = pd.read_csv(OUT / "matching.csv")
    current = pd.read_csv(SINGLE.out / "matching.csv")
    cols = ["genes", "control", "detection", "overlap"]
    pd.testing.assert_frame_equal(original[cols], current[cols], check_exact=True)
    with np.load(OUT / "design.npz") as d, np.load(SINGLE.out / "abundance.npz") as a:
        assert np.isfinite(a["mean"]).all() and (a["mean"] > 0).all()
        rows = d["rows"]
        assert a["depth"].shape == rows.shape and (a["depth"] > 0).all()
        u, ix, inv = np.unique(rows.ravel(), return_index=True, return_inverse=True)
        assert len(u) == source["unique_cells"]
        np.testing.assert_array_equal(a["depth"].ravel()[ix][inv], a["depth"].ravel())
        for p in PANELS:
            panels = d[f"genes{p}"]
            values = current[current.genes == p].set_index("control")["mean_log"]
            np.testing.assert_array_equal(values.index, np.arange(B + 1))
            np.testing.assert_allclose(values, a["mean"][panels].mean(axis=1), atol=1e-12, rtol=0)


def test_path_fraction():
    from ..regeneration import STAGES

    rows = pd.read_csv(SINGLE.out / "diameters.csv")
    assert len(rows) == 36 and not rows.duplicated(["genes", "cells", "draw", "input"]).any()
    with np.load(OUT / "design.npz") as design:
        for label, study in [("Single log", SINGLE), ("Archived two-step", ARCHIVED)]:
            with np.load(study.out / "geometry.npz") as g:
                for f in rows[rows.input == label].itertuples():
                    k = key_for(f.genes, f.draw, f.cells, "local")
                    x = g[k + "_xyz"]
                    indices = g[k + "_trace"]
                    h = g[k + "_h"]
                    np.testing.assert_allclose(
                        [pdist(x[indices]).max(), np.linalg.norm(x[f.a] - x[f.b])], [f.path_diameter, f.diameter]
                    )
                    np.testing.assert_allclose(f.diameter, g[k + "_diameter"])
                    assert f.a_on_path == (f.a in indices) and f.b_on_path == (f.b in indices)
                    left, right = design["stage"][DRAWS.index(f.draw), [f.a, f.b]]
                    assert (STAGES[left], STAGES[right]) == (f.stage_a, f.stage_b)
                    lifetimes = sorted(h[:, 1] - h[:, 0], reverse=True)
                    contrast = lifetimes[0] - sum(w * 2.0 ** (-i) for i, w in enumerate(lifetimes[1:], 1))
                    np.testing.assert_allclose(
                        [f.contrast, f.path_fraction, f.contrast_over_path_diameter, f.ring],
                        [contrast, f.path_diameter / f.diameter, contrast / f.path_diameter, g[k + "_ring"]],
                        atol=1e-12,
                    )
