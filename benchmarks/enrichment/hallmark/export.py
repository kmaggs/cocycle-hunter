"""Check complete paired fits and write reusable summaries, diagrams and point clouds."""

import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from ...statistics import diameter_score
from ...storage import save_npz, sha256, write_json
from ..coverage import require
from .core import CACHE, REFS, ROOT, SAMPLES
from .screen import GROUPS, OUTPUT, check_inputs, design, genes, jobs, location, samples


def rankings(frame):
    """Rank all draws first, then rank the median scores separately."""
    t = frame.copy()
    keys = ["recipe", "window"]
    t["sample_rank"] = t.groupby(keys + ["seed"]).ring.rank(ascending=False)
    t["top_five"] = t.sample_rank <= 5
    result = (
        t.groupby(keys + ["panel", "pathway"], sort=False)
        .agg(
            genes=("genes", "first"),
            cells=("cells", "first"),
            requested=("requested", "first"),
            min_pcs=("pcs", "min"),
            draws=("seed", "size"),
            valid=("ring", "count"),
            score=("ring", "median"),
            q25=("ring", lambda a: a.quantile(0.25)),
            q75=("ring", lambda a: a.quantile(0.75)),
            best=("sample_rank", "min"),
            worst=("sample_rank", "max"),
            top_five=("top_five", "sum"),
            contrast=("contrast", "median"),
            diameter=("diameter", "median"),
        )
        .reset_index()
    )
    result.loc[result.valid < result.draws, "score"] = np.nan
    result["rank"] = result.groupby(keys).score.rank(ascending=False)
    result = result.sort_values(keys + ["rank", "panel"])
    columns = keys + ["rank", "pathway", "genes", "score", "q25", "q75", "best", "worst", "top_five"]
    return t, result[columns + [k for k in result if k not in columns]]


def overview(t, summary):
    rows = []
    for (recipe, w), g in summary.groupby(["recipe", "window"]):
        z = g.set_index("pathway")
        primary = summary.loc[(summary.window == w) & (summary.recipe == "primary")].set_index("pathway").loc[z.index]
        matrix = t.loc[(t.window == w) & (t.recipe == recipe)].pivot(index="panel", columns="seed", values="ring")
        cors = matrix.corr(method="spearman").to_numpy()
        rank_pair = np.median(cors[np.triu_indices(len(cors), 1)]) if len(cors) > 1 else np.nan
        row = {
            "recipe": recipe,
            "window": w,
            "first": g.pathway.iloc[0],
            "top5_overlap": int(((primary["rank"] <= 5) & (z["rank"] <= 5)).sum()),
            "primary_rho": spearmanr(z.score, primary.score).statistic,
            "size_rho": spearmanr(z.score, z.genes).statistic,
            "pairwise_rho": rank_pair,
        }
        for target in REFS:
            row[target] = z.at[target, "rank"]
        rows.append(row)
    return pd.DataFrame(rows)


def pack(group, digest):
    """Keep exact float32 diagrams and diameter, pre/post geometry for every primary fit."""
    from .core import persistence

    records = pd.read_csv(CACHE / (group + ".csv"), float_precision="round_trip")
    expected = {(w, s, r, p) for w, s, p, opts in jobs(group) for r in opts}
    keys = ["window", "seed", "recipe", "panel"]
    require(
        len(records) == len(expected) and set(records[keys].itertuples(index=False, name=None)) == expected,
        "Missing or repeated fit",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for window, subset in records.groupby("window"):
        arrays, geometry, baseline = {}, {}, []
        for r in subset.itertuples():
            path = location(window, r.seed, r.recipe, r.panel)
            with np.load(path) as f:
                require(f["fingerprint"] == digest, "Old cache file")
                row = json.loads(str(f["row"].item()))
                for k, v in row.items():
                    if isinstance(v, float) and np.isnan(v):
                        require(pd.isna(getattr(r, k)), "Undefined value changed")
                    else:
                        require(v == getattr(r, k), f"Mismatched {k}")
                np.testing.assert_array_equal(f["rows"], samples(window, r.seed))
                np.testing.assert_array_equal(f["cols"], genes(window, r.recipe, r.panel))
                np.testing.assert_array_equal(r.pathway, design()["terms"][r.panel])
                ix, h = f["ids"], f["h"]
                require(len(ix) == len(set(ix)) and ix.min() >= 0 and ix.max() < r.cells, "Retained indices")
                if r.trim == "none":
                    np.testing.assert_array_equal(ix, np.arange(r.cells))
                key = f"{r.recipe}_{r.seed}_{r.panel:02}"
                arrays[key + "_h"] = h
                if r.trim != "none":
                    arrays[key + "_ids"] = ix.astype(np.uint16)
                if r.status == "insufficient_rank":
                    require(np.isnan(r.ring), "Invalid rank scored")
                    continue
                life = np.diff(h.astype(float), axis=1).ravel()
                require(len(h) == r.intervals and r.retained == len(ix), "Wrong retained counts")
                require((life > 0).all() and np.isfinite(life).all(), "Invalid diagram")
                np.testing.assert_allclose(diameter_score(life, r.diameter), r.ring, rtol=1e-13, atol=1e-14)
                if r.recipe == "primary" or r.seed == 0:
                    base, x = f["pc"], f["x"]
                    require(base.shape == x.shape == (r.cells, r.pcs), "Geometry shape")
                    np.testing.assert_allclose(pdist(x).max(), r.diameter, rtol=1e-14)
                    geometry[key + "_pc"] = base
                    geometry[key + "_x"] = x
                    if r.recipe == "primary":
                        unsmoothed, stats = persistence(base)
                        arrays[key + "_raw_h"] = unsmoothed.astype(np.float32)
                        baseline.append({"pathway": r.pathway, "panel": r.panel, "seed": r.seed, **stats})
                elif r.seed == SAMPLES[0] and r.pathway in REFS:
                    geometry[key + "_pc"] = f["pc"]
                    geometry[key + "_x"] = f["x"]
        save_npz(OUTPUT / f"{group}-{window}-diagrams.npz", **arrays)
        if baseline:
            pd.DataFrame(baseline).to_csv(OUTPUT / f"unsmoothed-{window}.csv", index=False)
        if geometry:
            if group == "full":
                for recipe in GROUPS[group]:
                    prefix = f"{recipe}_0_"
                    save_npz(
                        OUTPUT / f"{recipe}-geometry.npz", **{k: v for k, v in geometry.items() if k.startswith(prefix)}
                    )
            else:
                save_npz(OUTPUT / f"{group}-{window}-geometry.npz", **geometry)
        print(window, len(subset), "diagrams checked", flush=True)


def summarize():
    t = pd.concat([pd.read_csv(CACHE / (g + ".csv"), float_precision="round_trip") for g in GROUPS], ignore_index=True)
    require(len(t) == 9100 and not t.duplicated(["window", "seed", "recipe", "panel"]).any(), "Incomplete study")
    frame, summary = rankings(t)
    require(len(summary) == 1000 and (summary.groupby(["window", "recipe"]).size() == 50).all(), "Missing pathways")
    frame.to_csv(OUTPUT / "scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary.to_csv(OUTPUT / "rankings.csv", index=False)
    primary = summary[summary.recipe == "primary"].copy()
    primary.to_csv(OUTPUT / "primary.csv", index=False)
    over = overview(frame, summary)
    over.to_csv(OUTPUT / "overview.csv", index=False)
    print(over.round(3).to_string(index=False), flush=True)
    sources = sorted(f for f in OUTPUT.glob("*") if f.suffix in {".csv", ".npz", ".gz"})
    write_json(
        OUTPUT / "manifest.json",
        {
            "fingerprint": check_inputs(),
            "plan": sha256(ROOT / "SCREEN_PLAN.md"),
            "files": {f.name: sha256(f) for f in sources},
        },
    )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=[*GROUPS, "summarize"])
    args = cli.parse_args()
    if args.step == "summarize":
        summarize()
    else:
        pack(args.step, check_inputs())
