"""Descriptive paired L1 check. Keep the gene list and pooled count model fixed."""

import numpy as np
import pandas as pd

from ..fitters import principal_components
from ..geo_counts import COUNT_HASH, extract
from ..luminal import paired_draw, population
from ..pilot150.local import move
from ..pilot150.low_memory import diagram
from ..prostate import ANNOTATIONS, COUNTS, LABEL_HASH
from ..statistics import diameter_score
from ..storage import DOWNLOADS, save_npz, sha256
from .androgen import DRAWS, HERE
from .coverage import require
from .trace import trace


def main():
    with np.load(HERE / "design.npz") as design:
        target = design["target"]
        genes = design["names"][target]
        phi = design["phi"][target]
    counts, labels = DOWNLOADS / COUNTS, DOWNLOADS / ANNOTATIONS
    require(sha256(counts) == COUNT_HASH and sha256(labels) == LABEL_HASH, "Source changed")
    meta = pd.read_csv(labels, sep="\t")
    cohort = population(meta)
    x, names, depth, detected, _ = extract(counts, meta, cohort, genes.tolist())
    require(np.array_equal(genes, names) and detected.min() >= 200, "Mismatched matrix")
    mu = depth[:, None] * (x.sum(0) / depth.sum())
    z = (x - mu) / np.sqrt(mu + phi * mu**2)
    frozen = np.load(HERE / "residuals.npy", mmap_mode="r")
    result, paths, rows = {}, {}, []
    scores = np.zeros((3, 2))
    for i, draw in enumerate(DRAWS):
        l1, mixed, _ = paired_draw(cohort, draw)
        np.testing.assert_allclose(z[mixed], frozen[i][:, target], rtol=1e-12, atol=1e-12)
        require(np.array_equal(cohort.batchID.to_numpy()[l1], cohort.batchID.to_numpy()[mixed]), "Library change")
        require((cohort.subtype.to_numpy()[l1] == 1).all(), "Other types")
        rows.append(l1)
        before = principal_components(z[l1])
        after = move(before, 110, 6)
        for j, (label, cloud) in enumerate([("before", before), ("after", after)]):
            h, d = diagram(cloud)
            key = f"{draw}_{label}"
            scores[i, j] = diameter_score(h[:, 1] - h[:, 0], d)
            result["h_" + key] = h
            result["diameter_" + key] = np.asarray(d)
            result["cloud_" + key] = cloud
            paths[key] = trace(cloud, h)
            print(
                key,
                scores[i, j],
                "path",
                len(paths[key]),
                "stages",
                np.bincount(cohort.stage.to_numpy()[l1[paths[key]]], minlength=11),
                flush=True,
            )
    save_npz(HERE / "l1.npz", scores=scores, rows=np.stack(rows), **result)
    save_npz(HERE / "l1_traces.npz", **paths)


if __name__ == "__main__":
    main()
