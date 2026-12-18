"""Build and verify the two panel-independent prostate populations from GSE146811."""

import argparse
import gc
import importlib.metadata
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from ...fibroblasts import MARKERS
from ...geo_counts import COUNT_HASH, blocks
from ...luminal import TYPES, paired_draw, population
from ...prostate import ANNOTATIONS, COUNTS, LABEL_HASH
from ...storage import DOWNLOADS, integers, save_npz, sha256, write_json
from ..androgen_single import DESIGN
from ..cell_cycle import WINDOW
from ..coverage import GMT, LEGACY, ORTHOLOGS, require
from ..early_hvg import OUT as PREVIOUS
from ..early_hvg import RAW
from .core import CACHE, ROOT, SAMPLES, WINDOWS, N

RAW_MATRIX = CACHE / "counts.npz"
SINGLE = CACHE / "log.npz"
ARCHIVE = CACHE / "two.npz"
CELLS = ROOT / "design.npz"
MARKER_HASH = "eb666ba4f7b7a8b2845e1586d42687feaf813e9fa1fdadba89dacd4093411ac0"


def extract():
    """Stream the full raw matrix once. Use all features for library size."""
    from anndata.utils import make_index_unique

    CACHE.mkdir(parents=True, exist_ok=True)
    counts, labels = DOWNLOADS / COUNTS, DOWNLOADS / ANNOTATIONS
    require(sha256(counts) == COUNT_HASH and sha256(labels) == LABEL_HASH, "GEO inputs changed")
    meta = pd.read_csv(labels, sep="\t")
    frame = population(meta)
    extra = meta.loc[(meta.batchID == "T00_Unsorted_1") & meta.predType.isin(TYPES)]
    require(len(frame) == 16813 and len(extra) == 631, "Changed population")
    with h5py.File(counts) as h5:
        m = h5["matrix"]
        ids = pd.Index(m["barcodes"].asstr()[:])
        symbols = pd.Index(m["features/name"].asstr()[:])
        keep = ids.isin(pd.concat([frame.sampleID, extra.sampleID]))
        require(keep.sum() == 17444 and ids.is_unique and len(symbols) == 27998, "GEO layout")
        cuts = list(range(0, len(ids), 512)) + [len(ids)]
        p = m["indptr"][:].astype(np.int64)
        lengths = np.diff(p[cuts]).tolist()
        chunks = []
        for i, j, ix, x in zip(
            cuts[:-1], cuts[1:], blocks(m["indices"], lengths), blocks(m["data"], lengths), strict=True
        ):
            b = sparse.csr_matrix((integers(x), ix.astype(np.int32), p[i : j + 1] - p[i]), shape=(j - i, len(symbols)))
            if keep[i:j].any():
                chunks.append(b[keep[i:j]])
        raw = sparse.vstack(chunks, format="csr")
    del chunks
    raw.sum_duplicates()
    raw.eliminate_zeros()
    raw.sort_indices()
    require(raw.data.min() > 0 and raw.getnnz(axis=1).min() >= 200, "Invalid counts")
    depth = raw.sum(axis=1).A1
    mask = raw.getnnz(axis=0) >= 3
    print("Actual size", raw.shape, raw.nnz, mask.sum(), flush=True)
    require(mask.sum() == 19287, "Feature filter")
    names = make_index_unique(symbols)[mask]
    ambig = symbols.duplicated(keep=False)[mask]
    sparse.save_npz(RAW_MATRIX, raw[:, mask], compressed=False)
    save_npz(
        CACHE / "layout.npz",
        ids=ids[keep].to_numpy(str),
        names=names.to_numpy(str),
        depth=depth,
        ambig=ambig,
        original=symbols[mask].to_numpy(str),
        columns=np.flatnonzero(mask),
    )
    write_json(
        CACHE / "origin.json",
        {"raw": COUNT_HASH, "labels": LABEL_HASH, "counts": sha256(RAW_MATRIX), "layout": sha256(CACHE / "layout.npz")},
    )
    print("Extracted", len(frame), len(extra), mask.sum(), int(ambig.sum()), flush=True)


def samples(frame):
    early = np.flatnonzero(frame.stage.isin(WINDOW))
    require(len(early) == 6065, "Early window")
    res = {"early_rows": early, "seeds": np.array(SAMPLES)}
    for name in ("stage", "library", "subtype"):
        res[name] = frame[name].to_numpy(dtype=np.int8)
    full, short = [], []
    batches = frame.batchID.to_numpy()
    for seed in SAMPLES:
        rows = paired_draw(frame, seed)[1]
        rng = np.random.default_rng([seed, 20261218, 110])
        shared = rows[np.isin(rows, early)]
        extra = [
            rng.choice(np.setdiff1d(ix, shared), 60, replace=False)
            for ix in frame.groupby("batchID", sort=True).indices.values()
            if ix[0] in early
        ]
        more = np.concatenate([shared, rng.permutation(np.concatenate(extra))])
        require(len(shared) == 500 and np.isin(more, early).all(), "Unexpected pairing")
        for trial, per in ((rows, 50), (more, 110)):
            require(len(trial) == len(np.unique(trial)) == N, "Draw size")
            require((np.unique(batches[trial], return_counts=True)[1] == per).all(), "Balance")
        full.append(rows)
        short.append(more)
    res.update(all=np.stack(full), early=np.stack(short))
    with np.load(DESIGN) as orig:
        np.testing.assert_array_equal(orig["rows"][:, :N], res["all"][:3])
    return res


def logs(archive):
    """Compute a genuine single log and check all archived nonzero values."""
    import json

    from anndata.io import read_elem

    source = json.loads((CACHE / "origin.json").read_text())
    require(
        source
        == {
            "raw": COUNT_HASH,
            "labels": LABEL_HASH,
            "counts": sha256(RAW_MATRIX),
            "layout": sha256(CACHE / "layout.npz"),
        },
        "Rebuild raw matrix",
    )
    require(sha256(archive) == RAW and sha256(DOWNLOADS / ANNOTATIONS) == LABEL_HASH, "Changed data")
    frame = population(pd.read_csv(DOWNLOADS / ANNOTATIONS, sep="\t"))
    with np.load(CACHE / "layout.npz") as data:
        depth = data["depth"]
        ids = pd.Index(data["ids"])
        names = pd.Index(data["names"])
        ambig = data["ambig"]
    design = samples(frame)
    pos = ids.get_indexer(frame.sampleID)
    require(pos.min() >= 0 and len(np.unique(pos)) == len(pos), "Population")
    design.update(archive_rows=pos, depth=depth[pos], names=names.to_numpy(str), ambiguous=ambig)
    x = sparse.load_npz(RAW_MATRIX).astype(float)
    x.data *= np.repeat(1e4 / depth, np.diff(x.indptr))
    np.log1p(x.data, out=x.data)
    scale = 1e4 / x.sum(axis=1).A1
    design["scale"] = scale[pos]
    with h5py.File(archive) as h:
        np.testing.assert_array_equal(ids, h["obs/_index"].asstr()[:])
        np.testing.assert_array_equal(names, h["var/_index"].asstr()[:])
        np.testing.assert_array_equal(x.getnnz(axis=0), h["var/n_cells"][:])
        for layer in ("raw_counts", "log1p_10k"):
            ref = read_elem(h["layers"][layer])
            ref.sort_indices()
            np.testing.assert_array_equal(x.indptr, ref.indptr)
            np.testing.assert_array_equal(x.indices, ref.indices)
            err = 0.0
            for start in range(0, len(ids), 256):
                j = slice(start, start + 256)
                p = slice(x.indptr[start], x.indptr[min(start + 256, len(ids))])
                calc = (
                    x.data[p] / np.log(2)
                    if layer == "raw_counts"
                    else np.log1p(x.data[p] * np.repeat(scale[j], np.diff(x.indptr)[j]))
                )
                err = max(err, float(np.max(np.abs(ref.data[p] - calc))))
            print(layer, "maximum absolute error", err, flush=True)
            design["max_error_" + layer] = err
            require(err < 4e-6, "Cannot reconstruct expression")
            if layer == "log1p_10k":
                sparse.save_npz(ARCHIVE, ref, compressed=False)
            del ref
    sparse.save_npz(SINGLE, x, compressed=False)
    save_npz(CACHE / "design-base.npz", **design)
    with np.load(DESIGN) as old, np.load(PREVIOUS / "geometry.npz") as bio:
        df = {
            "androgen93": old["genes"][old["genes93"][0]],
            "early48": bio["Small_genes"],
            "early71": bio["Medium_genes"],
        }
        save_npz(ROOT / "pilot" / "panels.npz", **df)
        transfer = {}
        for name, items in df.items():
            columns = names.get_indexer(items)
            require(columns.min() >= 0 and not ambig[columns].any(), "Invalid transfer gene")
            window = "all" if name == "androgen93" else "early"
            for seed, rows in zip(SAMPLES[:3], design[window][:3], strict=True):
                transfer[f"{name}_{seed}"] = x[pos[rows]][:, columns].toarray()
    save_npz(CACHE / "transfer.npz", **transfer)
    print("Verified all 17,444 cells and prepared", len(transfer), "paired inputs", flush=True)


def highly_variable(x):
    import anndata as ad
    import scanpy as sc

    table = sc.pp.highly_variable_genes(ad.AnnData(x), flavor="seurat", inplace=False)
    return table.highly_variable.to_numpy(bool)


def memberships(gmt, orthologs, legacy):
    for path, digest in [(gmt, GMT), (orthologs, ORTHOLOGS), (legacy, LEGACY), (MARKERS, MARKER_HASH)]:
        require(sha256(path) == digest, f"Unexpected {path.name}")
    mapping = np.load(orthologs, allow_pickle=True).item()

    def mouse(genes):
        return {mapping[g] for g in genes if isinstance(mapping.get(g), str) and mapping[g]}

    pathways = {}
    for line in gmt.read_text().splitlines():
        name, _, *human = line.split("\t")
        pathways[name] = mouse(human)
    require(len(pathways) == 50, "Unexpected Hallmarks")
    markers = MARKERS.read_text().split()
    with np.load(CACHE / "design-base.npz") as f:
        data = dict(f)
    with h5py.File(legacy) as h, np.load(CACHE / "layout.npz") as base:
        np.testing.assert_array_equal(base["ids"], h["obs/_index"].asstr()[:])
        target = h["var/_index"].asstr()[:]
        require(len(target) == 2359 and h["var/highly_variable"][:].all(), "Unexpected historical genes")
    names = pd.Index(data["names"])
    data["historic"] = names.isin(target)
    np.testing.assert_array_equal(names[data["historic"]], target)
    data["terms"] = np.array(list(pathways))
    data["mapped"] = np.stack([names.isin(s) for s in pathways.values()])
    data["mapped_size"] = np.array([len(s) for s in pathways.values()])
    data["s"] = names.isin(mouse(markers[:43])) & ~data["ambiguous"]
    data["g2m"] = names.isin(mouse(markers[43:])) & ~data["ambiguous"]
    require(not (data["s"] & data["g2m"]).any(), "Conflicting markers")
    data["available"] = data["mapped"] & ~data["ambiguous"]
    data["columns"] = np.flatnonzero(data["available"].any(0) | data["s"] | data["g2m"])
    row = data["archive_rows"]
    windows = {"all": row, "early": row[data["early_rows"]]}
    sizes = pd.DataFrame(
        {
            "pathway": data["terms"],
            "mapped": data["mapped_size"],
            "historical": (data["mapped"] & data["historic"]).sum(1),
            "unique_measured": data["available"].sum(1),
            "ambiguous_excluded": (data["mapped"] & data["ambiguous"]).sum(1),
        }
    )
    for layer, path in (("single", SINGLE), ("two", ARCHIVE)):
        x = sparse.load_npz(path)
        data[layer + "_historic"] = highly_variable(x)
        if layer == "two":
            np.testing.assert_array_equal(data["two_historic"], data["historic"])
        print(layer, "historical", data[layer + "_historic"].sum(), flush=True)
        for w, rows in windows.items():
            selected = x[rows]
            hvg = highly_variable(selected)
            data[layer + "_" + w] = hvg
            sizes[layer + "_" + w] = (hvg & data["available"]).sum(1)
            print(
                layer,
                w,
                len(rows),
                hvg.sum(),
                "range",
                sizes[layer + "_" + w].min(),
                sizes[layer + "_" + w].max(),
                flush=True,
            )
            if layer == "single":
                detected = selected.getnnz(axis=0)
                eligible = (100 * detected >= len(rows)) & (
                    selected.max(axis=0).toarray().ravel() > selected.min(axis=0).toarray().ravel()
                )
                data["detect_" + w] = eligible
                sizes["detect_" + w] = (eligible & data["available"]).sum(1)
            del selected
        del x
        gc.collect()
    require(data["two_early"].sum() == 2496, "Archived early HVGs")
    ref = pd.read_csv(ROOT.parent / "coverage.csv").set_index("pathway").loc[data["terms"]]
    for left, right in (("mapped", "mapped"), ("historical", "historical"), ("detect_all", "eligible_pooled")):
        np.testing.assert_array_equal(sizes[left], ref[right])
    with np.load(ROOT / "pilot" / "panels.npz") as f:
        ar = data["available"][pathways_index(data, "Androgen Response")] & data["detect_all"]
        np.testing.assert_array_equal(np.sort(names[ar]), np.sort(f["androgen93"]))
    sizes.to_csv(ROOT / "coverage.csv", index=False)
    save_npz(CELLS, **data)
    print("Verified feature counts against pilot", flush=True)
    return data


def pathways_index(data, name):
    return list(data["terms"]).index(name)


def cache(data):
    """Keep gene-major expression outside Git. Scores use the verified positional design."""
    hashes = {}
    for layer, path in [("single", SINGLE), ("two", ARCHIVE)]:
        x = sparse.load_npz(path)[:, data["columns"]].tocsc()
        dest = CACHE / (layer + ".npy")
        a = np.lib.format.open_memmap(dest, mode="w+", shape=(x.shape[1], 16813), dtype=x.dtype)
        for first in range(0, x.shape[1], 128):
            sub = slice(first, first + 128)
            a[sub] = x[:, sub].toarray()[data["archive_rows"]].T
        a.flush()
        del x, a
        hashes[dest.name] = sha256(dest)
        hashes[path.name] = sha256(path)
    write_json(
        ROOT / "inputs.json",
        {
            "provenance": {
                "UMIs": COUNT_HASH,
                "annotations": LABEL_HASH,
                "Hallmarks": GMT,
                "orthologs": ORTHOLOGS,
                "pre_MAGIC": RAW,
                "March_MAGIC": LEGACY,
                "markers": MARKER_HASH,
                "androgen_design": sha256(DESIGN),
                "previous_geometry": sha256(PREVIOUS / "geometry.npz"),
            },
            "expression": hashes,
            "design": sha256(CELLS),
            "pilot_panels": sha256(ROOT / "pilot" / "panels.npz"),
            "seeds": list(SAMPLES),
            "features": {
                f"{key}_{w}": int(data[key + "_" + w].sum())
                for key in ("single", "two")
                for w in (*WINDOWS, "historic")
            },
            "versions": {
                k: importlib.metadata.version(k)
                for k in ("numpy", "scipy", "pandas", "scikit-learn", "anndata", "scanpy", "magic-impute", "ripser")
            },
            "archived_layer_max_abs_error": {k: float(data["max_error_" + k]) for k in ("raw_counts", "log1p_10k")},
        },
    )
    print("Design and expressions saved", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("gmt", "orthologs", "archive", "legacy"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = cli.parse_args()
    extract()
    logs(args.archive)
    cache(memberships(args.gmt, args.orthologs, args.legacy))
