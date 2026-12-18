"""Audit published pilot, pathway and historical scores without private expression data."""

import json
from itertools import product

import numpy as np
import pandas as pd
from ripser import ripser
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

from ...storage import sha256
from .additional import DIAG
from .biology import OUT as BIO
from .core import ROOT, SAMPLES, WINDOWS, keep_dense
from .historical import OUT as OLD
from .historical import PAPER
from .pilot import CHECK, DEST, DEVELOP, choose, summaries
from .screen import GROUPS, OUTPUT, design, genes, samples


def readp(path):
    return pd.read_csv(path, float_precision="round_trip")


def ring(h, diameter):
    """Independent dyadic calculation using repeated halving."""
    lives = sorted((float(y) - float(x) for x, y in h), reverse=True)
    if not lives:
        return 0.0
    assert lives[-1] > 0 and diameter > 0
    tail = 0.0
    for life in lives[:0:-1]:
        tail = (life + tail) / 2
    return (lives[0] - tail) / (np.sqrt(3) / 2 * diameter)


def test_decision_and_pilot_archives():
    lock = json.loads((DEST / "choice.json").read_text())
    assert lock.pop("plan") == sha256(DEST / "plan-as-run.txt")
    original = (DEST / "plan-as-run.txt").read_text()
    assert (
        original.replace("../../../pilot150/TABLES.md", "../../pilot150/TABLES.md")
        == (ROOT / "PILOT_PLAN.md").read_text()
    )
    assert lock.pop("draw_table") == sha256(DEST / "develop.csv")
    assert not set(DEVELOP) & set(CHECK)
    for kind, n in (("develop", 1680), ("check", 840), ("transfer", 135)):
        t = readp(DEST / f"{kind}.csv")
        assert len(t) == n and not t.duplicated(["seed", "case", "pcs", "trim"]).any()
        summary = summaries(t)
        pd.testing.assert_frame_equal(summary, readp(DEST / f"{kind}-summary.csv"))
        if kind == "develop":
            assert set(t.seed) == set(DEVELOP) and choose(summary) == lock
            assert (lock["pcs"], lock["trim"]) == (3, "none")
        if kind == "check":
            assert set(t.seed) == set(CHECK)
        with np.load(DEST / f"{kind}-fits.npz") as f:
            for row in t.itertuples():
                k = f"{row.case}_{row.seed}_d{row.pcs}_{row.trim}_"
                h, drop = f[k + "h"], f[k + "drop"]
                assert len(drop) == row.cells - row.retained and len(h) == row.intervals
                assert len(np.unique(drop)) == len(drop) and np.all(drop < row.cells)
                assert np.isclose(ring(h, row.diameter), row.ring, atol=1e-12, rtol=0)
                if row.case in ("mixed", "cycle"):
                    if row.phase_status == "ok":
                        phase = f[k + "phase"]
                        np.testing.assert_allclose(np.isfinite(phase).sum() / row.cells, row.coverage)
                        np.testing.assert_allclose(row.recovery, row.agreement * row.coverage)
                    else:
                        assert row.recovery == 0 and row.coverage == 0


def test_tied_density_bound_keeps_the_boundary():
    tied = np.zeros((100, 3))
    np.testing.assert_array_equal(keep_dense(tied, 5), np.arange(100))
    tied[-2:, 0] = 100
    np.testing.assert_array_equal(keep_dense(tied, 5), np.arange(98))
    np.testing.assert_array_equal(keep_dense(tied, 1), np.arange(100))


def test_balanced_design():
    d = design()
    assert len(np.unique(d["archive_rows"])) == 16813 and len(d["early_rows"]) == 6065
    assert ((d["stage"][d["early_rows"]] >= 4) & (d["stage"][d["early_rows"]] <= 8)).all()
    for s in SAMPLES:
        a, b = samples("all", s), samples("early", s)
        assert len(np.intersect1d(a, b)) == 500
        np.testing.assert_array_equal(b[:500], a[np.isin(a, d["early_rows"])])
        for ids, per in ((a, 50), (b, 110)):
            assert len(np.unique(ids)) == len(ids) == 1100
            labels = d["stage"][ids] * 2 + d["library"][ids]
            assert (np.unique(labels, return_counts=True)[1] == per).all()
    assert not (d["available"] & d["ambiguous"]).any()
    assert all(len(set(d["names"][genes(w, "primary", p)])) >= 3 for w, p in product(WINDOWS, range(50)))
    for w in WINDOWS:
        assert len({samples(w, s).tobytes() for s in SAMPLES}) == 10
        for p in range(50):
            base = genes(w, "primary", p)
            for alt in ("pc2", "pc5", "post02", "renorm", "second"):
                np.testing.assert_array_equal(base, genes(w, alt, p))
            np.testing.assert_array_equal(genes(w, "cross", p), genes(WINDOWS[1 - WINDOWS.index(w)], "primary", p))
    with np.load(DEST / "panels.npz") as panels:
        i = list(d["terms"]).index("Androgen Response")
        assert set(d["names"][genes("all", "detected", i)]) == set(panels["androgen93"])


def test_primary_public_files():
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    assert sha256(ROOT / "SCREEN_PLAN.md") == manifest["plan"]
    for file, digest in manifest["files"].items():
        assert sha256(OUTPUT / file) == digest
    d = design()
    t = readp(OUTPUT / "scores.csv.gz")
    assert len(t) == 9100 and not t.duplicated(["window", "recipe", "panel", "seed"]).any()
    assert (t.status == "ok").sum() == 9080
    reduced = t[t.status == "reduced_rank"]
    assert set(reduced.pathway) == {"Pancreas Beta Cells"} and set(reduced.recipe) == {"pc5"}
    assert set(reduced.pcs) == {3, 4}
    assert (t.loc[t.recipe == "primary", "pcs"] == 3).all()
    r = readp(OUTPUT / "rankings.csv")
    assert len(r) == 1000
    for (w, rec), g in t.groupby(["window", "recipe"]):
        assert set(g.seed) == ({0} if rec.startswith("full") else set(SAMPLES))
        matrix = g.pivot(index="panel", columns="seed", values="ring")
        ranks = rankdata(-matrix.to_numpy(), axis=0, method="average")
        result = r[(r.window == w) & (r.recipe == rec)].sort_values("panel")
        np.testing.assert_array_equal(result.pathway, d["terms"])
        np.testing.assert_array_equal(result.genes, [len(genes(w, rec, p)) for p in range(50)])
        np.testing.assert_array_equal(result.score, np.median(matrix.to_numpy(), axis=1))
        np.testing.assert_array_equal(result["rank"], rankdata(-result.score))
        np.testing.assert_array_equal(result.top_five, (ranks <= 5).sum(1))
        np.testing.assert_array_equal(result.best, ranks.min(1))
        np.testing.assert_array_equal(result.worst, ranks.max(1))
        np.testing.assert_allclose(result[["q25", "q75"]], np.quantile(matrix, [0.25, 0.75], axis=1).T)


def test_diagrams_and_retained_masks():
    t = readp(OUTPUT / "scores.csv.gz")
    for group, rs in GROUPS.items():
        for w, g in t[t.recipe.isin(rs)].groupby("window"):
            with np.load(OUTPUT / f"{group}-{w}-diagrams.npz") as a:
                for row in g.itertuples():
                    key = f"{row.recipe}_{row.seed}_{row.panel:02}"
                    h = a[key + "_h"]
                    assert len(h) == row.intervals
                    assert abs(row.ring - ring(h, row.diameter)) < 1e-12
                    if row.recipe == "post02":
                        ids = a[key + "_ids"].astype(int)
                        assert len(ids) == row.retained and 1078 <= len(ids) <= 1100
                        assert np.all(np.diff(ids) > 0) and ids[-1] < 1100
            if group == "main":
                before = readp(DIAG / "before-draws.csv").query("window==@w")
                with np.load(OUTPUT / f"{group}-{w}-diagrams.npz") as a:
                    for row in before.itertuples():
                        h = a[f"primary_{row.seed}_{row.panel:02}_raw_h"]
                        assert abs(row.ring - ring(h, row.diameter)) < 1e-12


def test_against_full_ripser():
    for w, name in [("all", "Androgen Response"), ("early", "E2F Targets")]:
        j = list(design()["terms"]).index(name)
        with np.load(OUTPUT / f"main-{w}-geometry.npz") as f, np.load(OUTPUT / f"main-{w}-diagrams.npz") as a:
            key = f"primary_{SAMPLES[0]}_{j:02}"
            x = f[key + "_x"]
            h = a[key + "_h"]
            brute = ripser(squareform(pdist(x)), maxdim=1, coeff=3, distance_matrix=True)["dgms"][1]
            np.testing.assert_array_equal(h, brute[np.lexsort(brute.T)])
            np.testing.assert_array_equal(keep_dense(x, 2), a[f"post02_{SAMPLES[0]}_{j:02}_ids"])


def test_historical_and_crossed_masks():
    d = design()
    i = list(d["terms"]).index("Androgen Response")
    history = set(d["names"][d["mapped"][i] & d["historic"]])
    refit = set(d["names"][genes("all", "second_hvg", i)])
    assert (history - refit, refit - history) == ({"Pgm3"}, {"Abcc4"})
    masks = {}
    for recipe in ["march", "replayed", "fixed", "refit", "crossed"]:
        table = readp(OLD / f"{recipe}.csv")
        assert len(table) == (100 if recipe == "crossed" else 50)
        if recipe == "march":
            observed = table.set_index("pathway")
            for name, s in PAPER.items():
                assert f"{observed.at[name, 'score99']:.4f}" == s
        if recipe != "crossed":
            with np.load(OLD / f"{recipe}_design.npz") as a:
                masks[recipe] = a["selected"]
                assert len(np.unique(masks[recipe])) == 1933
        with np.load(OLD / f"{recipe}.npz") as archive:
            for r in table.itertuples():
                key = f"{r.input}_{r.panel:02}_" if recipe == "crossed" else f"p{r.panel:02}_"
                y, ix, h = archive[key + "pc"], archive[key + "ix"], archive[key + "h"].astype(float)
                assert len(ix) == len(np.unique(ix)) == r.kept and len(y) == 1933
                if recipe == "crossed":
                    with np.load(OLD / f"{r.masks}.npz") as orig:
                        np.testing.assert_array_equal(ix, orig[f"p{r.panel:02}_ix"])
                lives = np.sort(np.diff(h, axis=1).ravel())[::-1]
                s = 0
                if len(lives):
                    s = lives[0] - 98 * np.sum(lives[1:6] / 99.0 ** np.arange(1, min(len(lives), 6)))
                assert abs(s / (r.diameter * np.sqrt(0.75)) - r.score99) < 1e-12
    assert len(np.intersect1d(masks["replayed"], masks["fixed"])) == 444
    with np.load(OLD / "replayed.npz") as a, np.load(OLD / "fixed.npz") as b:
        k = f"p{i:02}_ix"
        assert len(np.intersect1d(masks["replayed"][a[k]], masks["fixed"][b[k]])) == 396


def test_held_out_markers_and_orientation():
    t = readp(BIO / "paired-markers.csv")
    d = design()
    assert len(t) == 90 and (t.status == "ok").all()
    with np.load(BIO / "paired-markers.npz") as a:
        excluded = d["available"].any(0) & (d["single_early"] | d["two_early"])
        for k in ("s", "g2m"):
            expected = np.flatnonzero(d[k] & ~excluded)
            np.testing.assert_array_equal(a[k + "_cols"], expected)
        for row in t.itertuples():
            key = f"{row.recipe}_{row.seed}_{list(d['terms']).index(row.pathway):02}_"
            ix = a[key + "support"]
            rows = a[key + "rows"][ix]
            phi = a[key + "phase"][ix] * 2 * np.pi
            data = a[key + "signals"][ix]
            group = d["stage"][rows] * 2 + d["library"][rows]
            intercepts = np.equal.outer(group, np.unique(group)).astype(float)
            z = np.c_[intercepts, np.cos(phi), np.sin(phi)]
            b = np.linalg.lstsq(z, data, rcond=None)[0]
            resid = data - z @ b
            residual0 = data - intercepts @ np.linalg.lstsq(intercepts, data, rcond=None)[0]
            r2 = 1 - np.linalg.norm(resid, axis=0) ** 2 / np.linalg.norm(residual0, axis=0) ** 2
            np.testing.assert_allclose([row.s_r2, row.g2m_r2], r2, atol=1e-12)
            u = b[-2:] / np.linalg.norm(b[-2:], axis=0)
            angle = np.rad2deg(np.arccos(np.clip(u[:, 0] @ u[:, 1], -1, 1)))
            assert abs(row.gap_deg - angle) < 1e-9


def test_androgen_chronology():
    from itertools import combinations

    triples = np.array(list(combinations(range(11), 3)))
    d = design()
    success = failed = 0
    for part in ["main", "other"]:
        t = readp(BIO / f"{part}.csv").query("pathway=='Androgen Response'")
        with np.load(BIO / f"{part}.npz") as a:
            for row in t.itertuples():
                if row.status != "ok":
                    failed += 1
                    assert row.status == "Winding check failed" and np.isnan(row.native)
                    continue
                key = f"{row.recipe}_{row.seed}_{list(d['terms']).index(row.pathway):02}_"
                ix = a[key + "support"]
                y = np.exp(2j * np.pi * a[key + "phase"][ix])
                labels = d["stage"][a[key + "rows"][ix]]
                phase = np.angle([y[labels == j].mean() for j in range(11)])
                pos = np.argsort(np.argsort(phase))
                i, j, k = pos[triples].T
                agreement = np.mean((pos.size + j - i) % 11 < (pos.size + k - i) % 11)
                assert abs(row.native - max(agreement, 1 - agreement)) < 1e-12
                success += 1
    assert (success, failed) == (89, 1)


def test_display_data_match_underlying_scores():
    from base64 import b64decode

    source = (ROOT / "figures/cloud-data.js").read_text()
    data = json.loads(source.removeprefix("const prostateStudy = ").removesuffix(";\n"))
    d = design()
    np.testing.assert_array_equal(data["names"], d["terms"])
    score = readp(OUTPUT / "scores.csv.gz").set_index(["window", "recipe", "seed", "panel"])
    ranks = readp(OUTPUT / "rankings.csv").set_index(["window", "recipe", "panel"])
    count = 0
    for w in WINDOWS:
        np.testing.assert_array_equal(data["stage"][w], d["stage"][d[w]])
        assert len(data["sets"][w]) == 50
        for p, recipes in enumerate(data["sets"][w]):
            assert len(recipes["primary"]["clouds"]) == 10
            for method, series in recipes.items():
                assert series["rank"] == ranks.at[(w, method, p), "rank"]
                assert series["top"] == ranks.at[(w, method, p), "top_five"]
                for i, cloud in enumerate(series["clouds"]):
                    k = w, method, SAMPLES[i], p
                    assert cloud["place"] == score.at[k, "sample_rank"]
                    assert abs(cloud["score"] - score.at[k, "ring"]) < 5.01e-7
                    assert len(b64decode(cloud["base"])) == 1100 * 6
                    assert len(b64decode(cloud["smooth"])) == score.at[k, "retained"] * 6
                    assert len(b64decode(cloud["h"])) == score.at[k, "intervals"] * 4
                    count += 1
    assert count == 1000 + 2 * 4 * 8
