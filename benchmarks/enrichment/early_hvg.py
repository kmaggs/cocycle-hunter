"""Early-regeneration HVGs, paired local PCA and exact H1 on the original log layer."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.distance import pdist, squareform

from ..fibroblasts import MARKERS
from ..fitters import principal_components
from ..pilot150.low_memory import intervals
from ..statistics import diameter_score
from ..storage import save_npz, sha256
from .androgen import DRAWS, HERE
from .cell_cycle import OUT as PREVIOUS
from .cell_cycle import WINDOW
from .coverage import ORTHOLOGS, require
from .ties import move

RAW = "58150eae8fa1d0d94d686d2903cefb021a1b761bc6af03224ba980f93361974e"
OUT = PREVIOUS / "early-hvg"
SIZES = {"Small": 48, "Medium": 71, "Large": 251}
COHORTS = ["full"] + [str(d) for d in DRAWS]


def loop_path(distance, h, cochain):
    """Only draw a cycle when it pairs nontrivially with the leading class over F3."""
    life = h[:, 1] - h[:, 0]
    birth, death = h[life.argmax()]
    if (life == life.max()).sum() == 1:
        edges = np.argwhere(np.triu(distance == birth, 1))
        # Equal edge lengths can produce several candidates even for a unique bar.
        # Keep zero-weight edges for duplicates. Only accept a path with nonzero pairing.
        u, v = np.nonzero(np.tril(distance < birth, -1))
        graph = csr_matrix((distance[u, v], (u, v)), shape=distance.shape)
        for i, j in edges:
            _, prev = dijkstra(graph, directed=False, indices=i, return_predecessors=True)
            if prev[j] < 0:
                continue
            path = [int(j)]
            while path[-1] != i:
                t = int(prev[path[-1]])
                require(t >= 0 and len(path) < len(distance), "No path through earlier edges")
                path.append(t)
            path = np.array(path)
            nxt = np.roll(path, -1)
            require(distance[path, nxt].max() == birth and birth < death, "Invalid birth edge")
            if cochain[path, nxt].sum() % 3:
                return path
    return np.array([], dtype=int)


def measure(pts):
    dist = pdist(pts)
    matrix = squareform(dist.astype(np.float32))
    h, c = intervals(matrix, representative=True, max_cells=6065)
    require(len(h) > 0 and np.isfinite(h).all() and (h[:, 1] > h[:, 0]).all(), "Invalid H1")
    path = loop_path(matrix, h, c)
    lifespan = h[:, 1] - h[:, 0]
    diameter = float(dist.max())
    b, d = h[lifespan.argmax()]
    return (
        h,
        path,
        {
            "ring": diameter_score(lifespan, diameter),
            "diameter": diameter,
            "birth": b,
            "death": d,
            "longest": d - b,
            "second": np.sort(lifespan)[-2] if len(h) > 1 else 0,
            "intervals": len(h),
        },
    )


def gene_table(log, names, early, mapping):
    """Determine the HVGs across the transcriptome before intersecting with a pathway."""
    import anndata as ad
    import scanpy as sc
    from velocycle.utils import get_cycling_gene_set

    def highly_variable(x):
        d = ad.AnnData(x, var=pd.DataFrame(index=names))
        mask = sc.pp.highly_variable_genes(d, flavor="seurat", inplace=False).highly_variable
        return set(names[mask])

    pooled = highly_variable(log)
    selected = highly_variable(early)
    require((len(pooled), len(selected)) == (2359, 2496), "Changed HVGs")
    rows = []
    for label in SIZES:
        symbols = get_cycling_gene_set(size=label, species="Human")
        genes = {mapping[g] for g in symbols if isinstance(mapping.get(g), str)} & set(names)
        rows.extend((label, g, g in pooled, g in selected) for g in sorted(genes))
    df = pd.DataFrame(rows, columns=["VeloCycle set", "Mouse gene", "Global HVG", "Early regeneration HVG"])
    out = OUT / "panels.csv"
    if out.exists():
        pd.testing.assert_frame_equal(df, pd.read_csv(out))
    else:
        df.to_csv(out, index=False)
    return df


def prepare(raw, orthologs):
    for src, want in [
        (raw, RAW),
        (orthologs, ORTHOLOGS),
        (MARKERS, "eb666ba4f7b7a8b2845e1586d42687feaf813e9fa1fdadba89dacd4093411ac0"),
    ]:
        require(sha256(src) == want, f"Changed input {src.name}")
    with h5py.File(raw) as h:
        obs = read_elem(h["obs"])
        names = read_elem(h["var"]).index
        sel = obs.timepoint.str.slice(1, 3).astype(int).isin(WINDOW)
        obs = obs[sel]
        log = read_elem(h["layers/log1p_10k"])
        x = log[sel.to_numpy()]
    require(x.shape == (6065, 19287) and obs.index.is_unique and names.is_unique, "Changed archive")
    mapping = np.load(orthologs, allow_pickle=True).item()
    meta = gene_table(log, names, x, mapping)
    del log
    panels = {
        k: sorted(meta.loc[(meta["VeloCycle set"] == k) & meta["Early regeneration HVG"], "Mouse gene"]) for k in SIZES
    }
    require({k: len(set(v)) for k, v in panels.items()} == SIZES, "Wrong panels")
    stages = obs.timepoint.str.slice(1, 3).astype(int).to_numpy()
    libs = obs.batchID.astype(str).str.rsplit("_", n=1).str[-1].astype(int).to_numpy()
    samples = {"full": np.arange(len(obs))}
    with np.load(HERE / "reference.npz") as ref:
        for j, draw in enumerate(DRAWS):
            mask = np.isin(ref["stage"][j], WINDOW)
            ids = ref["ids"][j][mask]
            rows = obs.index.get_indexer(ids)
            require(rows.min() >= 0 and len(np.unique(rows)) == len(rows) == 500, "Wrong sample")
            require(np.all(stages[rows] == ref["stage"][j][mask]), "Stage mismatch")
            require(
                sorted(obs.iloc[rows].batchID.value_counts().loc[lambda a: a > 0]) == [50] * 10, "Library imbalance"
            )
            samples[str(draw)] = rows
    markers = MARKERS.read_text().split()
    excluded = set().union(*panels.values())
    result = {"stage": stages, "library": libs}
    for group, gs in [("s", markers[:43]), ("g2m", markers[43:])]:
        genes = sorted(({mapping.get(g) for g in gs} & set(names)) - excluded)
        require(len(genes) > 0, "No markers")
        result[group + "_genes"] = np.array(genes)
        result[group] = np.asarray(x[:, names.get_indexer(genes)].astype(float).mean(1)).ravel()
    require(not set(result["s_genes"]) & set(result["g2m_genes"]), "Marker overlap")
    for group, rows in samples.items():
        result[group + "_rows"] = rows
    save_npz(HERE / "early_hvg" / "ids.npz", ids=obs.index.to_numpy(dtype=str))
    print("Verified samples and marker sets", len(result["s_genes"]), len(result["g2m_genes"]), flush=True)
    return x, names, panels, samples, result


def run(raw, orthologs):
    OUT.mkdir(exist_ok=True, parents=True)
    x, names, panels, samples, result = prepare(raw, orthologs)
    records = []
    for label, gs in panels.items():
        cols = names.get_indexer(gs)
        require(min(cols) >= 0, "Missing HVGs")
        result[label + "_genes"] = np.array(gs)
        panel = x[:, cols].toarray().astype(float)
        for cohort, rows in samples.items():
            k = len(rows) // 10
            pcs = principal_components(panel[rows])
            for state in ["before", "after"]:
                pts = pcs if state == "before" else move(pcs, k, 6)
                h, path, stats = measure(pts)
                key = f"{label}_{cohort}_{state}"
                result[key] = pts
                result[key + "_h"] = h
                result[key + "_trace"] = path
                records.append(
                    dict(
                        panel=label,
                        genes=len(gs),
                        sample=cohort,
                        cells=len(rows),
                        state=state,
                        neighbors=0 if state == "before" else k,
                        **stats,
                    )
                )
                print(key, len(h), len(path), round(stats["ring"], 5), flush=True)
    save_npz(OUT / "geometry.npz", **result)
    pd.DataFrame(records).to_csv(OUT / "scores.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("orthologs", type=Path)
    a = p.parse_args()
    run(a.raw, a.orthologs)
