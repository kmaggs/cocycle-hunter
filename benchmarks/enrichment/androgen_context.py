"""Recover the earlier 1,100-cell stage-order scores from saved estimates without refitting."""

import json
from itertools import product

import numpy as np
import pandas as pd

from ..recheck import order, stage_triples
from ..storage import WORK, sha256
from .androgen import DRAWS
from .androgen_stages import CACHE, OUT
from .coverage import require

METHODS = ("chunter", "pca", "velocycle", "scprisma", "pc1", "dpt")


def old_scores():
    rows = []
    with np.load(CACHE / "mapping.npz") as m, np.load(OUT / "design.npz") as design:
        ids = m["ids"][:, :1100]
        small = set(design["genes"][design["genes29"][0]])
        large = set(design["genes"][design["genes93"][0]])
        stage = design["stage"][:, :1100]
    for population, panel, draw in product(["pooled", "L1"], ["prostate_legacy", "prostate"], range(49001, 49021)):
        pooled = population == "pooled"
        root = WORK / "luminal" if pooled else WORK
        task = f"{panel}_{draw}"
        with np.load(root / "inputs" / (task + ".truth.npz")) as t:
            labels = t["stage"]
            symbols = set(t["genes"])
            if pooled and draw in DRAWS:
                np.testing.assert_array_equal(t["ids"], ids[DRAWS.index(draw)])
                np.testing.assert_array_equal(labels, stage[DRAWS.index(draw)])
        if panel == "prostate_legacy":
            require(symbols == small, "Historical panel mismatch")
        checksum = sha256(root / "inputs" / (task + ".npz"))
        methods = METHODS if pooled else (*METHODS, "scprisma_alpha")
        for method in methods:
            tag = "pca" if method == "pc1" else method
            linear = method in ["pc1", "dpt"]
            file = root / "fits" / task / (tag + ".npz")
            meta = json.loads(file.with_suffix(".json").read_text())
            require(
                meta["status"] == "ok"
                and meta["method"] == tag
                and meta["inputs"] == checksum
                and meta["output"] == sha256(file),
                "Saved fit failed verification",
            )
            with np.load(file) as data:
                v = data["linear" if linear else "phase"]
                require(len(v) == len(labels) and np.isfinite(v).all(), "Bad estimates")
                rows.append(
                    {
                        "population": population,
                        "panel": panel,
                        "draw": draw,
                        "genes": len(symbols),
                        "same_cell_ids_and_genes": pooled and draw in DRAWS and symbols in [small, large],
                        "method": method,
                        "cells": len(v),
                        "native": np.nan if linear else stage_triples(v, labels),
                        "rank": stage_triples(order(v, linear), labels),
                    }
                )
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "prior_draws.csv", index=False)
    return f


if __name__ == "__main__":
    f = old_scores()
    index = ["population", "panel", "method"]
    allfits = f.groupby(index)
    matched = f[f.same_cell_ids_and_genes].groupby(index)
    stats = allfits[["native", "rank"]].mean().add_prefix("mean20_")
    stats["draws"] = allfits.size()
    stats = stats.join(matched[["native", "rank"]].median().add_prefix("matched_median_"))
    stats["matched_draws"] = matched.size().reindex(stats.index, fill_value=0)
    stats.to_csv(OUT / "prior_summary.csv")
    print(stats.round(4).to_string())
