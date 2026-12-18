"""Count usable Hallmark genes before scoring any pathway in the prostate study."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ..geo_counts import COUNT_HASH, extract
from ..luminal import paired_draw, population
from ..prostate import ANNOTATIONS, COUNTS, LABEL_HASH, gene_symbols
from ..storage import DOWNLOADS, sha256

GMT = "f55f55619d7c5a527bd91558a689f212dcde1ee8b7764db7937509b3ef79e33e"
ORTHOLOGS = "892b8505818b832498987ad5d7037084b34c9017affc5e2c17858a94a3bea16d"
LEGACY = "0d93387fc9d367ca10faf0c701e3dad2a2286f42216365875c1109b696f433c5"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def eligible(x):
    """Detected in at least 1% of cells and nonconstant."""
    return (100 * np.count_nonzero(x, axis=0) >= len(x)) & (np.ptp(x, axis=0) > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("gmt", "orthologs", "legacy"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".csv"))
    a = parser.parse_args()
    counts, labels = DOWNLOADS / COUNTS, DOWNLOADS / ANNOTATIONS
    for path, digest in [
        (a.gmt, GMT),
        (a.orthologs, ORTHOLOGS),
        (a.legacy, LEGACY),
        (counts, COUNT_HASH),
        (labels, LABEL_HASH),
    ]:
        require(sha256(path) == digest, f"Unexpected input {path.name}")

    # Only deserialize the exact archived mapping checked above.
    mapping = np.load(a.orthologs, allow_pickle=True).item()
    terms = {}
    for line in a.gmt.read_text().splitlines():
        name, _, *human = line.split("\t")
        terms[name] = {mapping[g] for g in human if isinstance(mapping.get(g), str) and mapping[g]}
    require(len(terms) == 50, "Unexpected Hallmarks")
    with h5py.File(a.legacy, "r") as h5:
        old = set(h5["var/_index"].asstr()[:])
    androgen = terms["Androgen Response"]
    full, original, _ = gene_symbols()
    require((androgen == set(full) and (androgen & old) == set(original)), "Androgen mapping")
    require(len(old) == 2359, "Unexpected historical universe")

    with h5py.File(counts, "r") as h5:
        features = pd.Index(h5["matrix/features/name"].asstr()[:])
    unique = set(features[~features.duplicated(keep=False)])
    wanted = sorted(set.union(*terms.values()) & unique)
    meta = pd.read_csv(labels, sep="\t")
    frame = population(meta)
    matrix, names, _, detected, _ = extract(counts, meta, frame, wanted)
    keep = detected >= 200
    frame, matrix = frame.loc[keep].reset_index(drop=True), matrix[keep]
    require(names == wanted and len(frame) == 16813, "Unexpected panel")
    masks = []
    for seed in range(49001, 49021):
        _, rows, _ = paired_draw(frame, seed)
        require(len(rows) == 1100 and len(set(rows)) == 1100, "Invalid draw")
        masks.append(eligible(matrix[rows]))
    masks = np.array(masks)
    common = eligible(matrix)
    print(f"{len(frame)} cells, {len(wanted)} unambiguous genes, {common.sum()} eligible Hallmark genes")
    records = []
    for name, members in terms.items():
        indices = np.isin(names, sorted(members))
        selected = masks[:, indices]
        n = selected.sum(axis=1)
        records.append(
            {
                "pathway": name,
                "historical": len(members & old),
                "mapped": len(members),
                "unique_in_raw": indices.sum(),
                "eligible_pooled": common[indices].sum(),
                "draw_min": n.min(),
                "draw_median": np.median(n),
                "draw_max": n.max(),
                "in_every_draw": selected.all(axis=0).sum(),
                "in_any_draw": selected.any(axis=0).sum(),
            }
        )
    result = pd.DataFrame(records)
    print(result.loc[result.pathway == "Androgen Response"].to_string(index=False))
    print(result.describe().loc[["min", "50%", "max"]].to_string())
    result.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
