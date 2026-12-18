"""Audit the historical two-step transform against public counts and the pre-MAGIC archive."""

import argparse
import itertools
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ..geo_counts import COUNT_HASH, blocks
from ..prostate import ANNOTATIONS, COUNTS, LABEL_HASH
from ..storage import DOWNLOADS, sha256, write_json
from .androgen_stages import CACHE, OUT, RAW


def verify(start, raw):
    assert sha256(raw) == RAW
    assert sha256(start) == "c3f13013f4a3b66e57ed06e7f6e43d88138642d07a36112b22a82f3c1bcba7c2"
    counts = DOWNLOADS / COUNTS
    assert sha256(counts) == COUNT_HASH
    with h5py.File(start) as h, h5py.File(counts) as g:
        x = h["X"]
        m = g["matrix"]
        names = h["var/_index"].asstr()[:]
        original = m["features/name"].asstr()[:]
        changed = names != original
        print("Changed names", changed.sum(), names[changed][:6], original[changed][:6])
        assert all(a.startswith((b + "-", b + ".")) for a, b in zip(names[changed], original[changed]))
        ids = h["obs/_index"].asstr()[:]
        assert np.array_equal(ids, m["barcodes"].asstr()[:])
        ptr = m["indptr"][:]
        assert np.array_equal(x["indptr"][:], ptr)
        cuts = np.r_[np.arange(0, len(ids), 384), len(ids)]
        limits = np.diff(ptr[cuts])
        diff = []
        for a, b, i, c in zip(
            cuts[:-1], cuts[1:], blocks(m["indices"], limits), blocks(m["data"], limits), strict=True
        ):
            ix = slice(ptr[a], ptr[b])
            assert np.array_equal(i, x["indices"][ix])
            s = ptr[a : b + 1] - ptr[a]
            depth = np.add.reduceat(c, s[:-1])
            proposed = np.log2(1 + 10000 * c / np.repeat(depth, np.diff(s)))
            err = np.max(np.abs(proposed - x["data"][ix]))
            diff.append(err)
        print("Maximum absolute error on all stored entries", max(diff))
        assert max(diff) < 1e-5
        receipt = {
            "raw_geo": COUNT_HASH,
            "archived_starting_matrix": sha256(start),
            "cells": len(ids),
            "columns": len(names),
            "renamed_duplicates": int(changed.sum()),
            "nonzero": int(ptr[-1]),
            "max_abs_error_log2_10k": float(max(diff)),
        }

    # The notebook called the old starting matrix 'raw_counts' and then renormalized it.
    with h5py.File(raw) as h, h5py.File(start) as g:
        rows = pd.Index(ids).get_indexer(h["obs/_index"].asstr()[:])
        cols = pd.Index(names).get_indexer(h["var/_index"].asstr()[:])
        assert min(rows) >= 0 and min(cols) >= 0
        selected = np.full(len(ids), -1)
        selected[rows] = np.arange(len(rows))
        matrix = g["X"]
        errors = []

        def view(q, a, b, n):
            p = q["indptr"][a : b + 1]
            loc = slice(p[0], p[-1])
            return csr_matrix((q["data"][loc], q["indices"][loc], p - p[0]), shape=(b - a, n))

        for a, b in itertools.pairwise(cuts):
            keep = np.flatnonzero(selected[a:b] >= 0)
            if not len(keep):
                continue
            ids2 = selected[a:b][keep]
            assert np.all(np.diff(ids2) == 1)
            r, t = ids2[0], ids2[-1] + 1
            expected = view(matrix, a, b, len(names))[keep][:, cols]
            actual = view(h["layers/raw_counts"], r, t, len(cols))
            assert (expected != actual).nnz == 0
            transformed = view(h["layers/log1p_10k"], r, t, len(cols))
            assert np.array_equal(transformed.indptr, actual.indptr) and np.array_equal(
                transformed.indices, actual.indices
            )
            dep = actual.astype(float).sum(1).A1
            values = np.log1p(10000 * actual.data.astype(float) / np.repeat(dep, np.diff(actual.indptr)))
            errors.append(float(np.max(abs(values - transformed.data))))
        print("Luminal renormalization, max absolute error", max(errors))
        assert max(errors) < 1e-5
        receipt.update(
            luminal_cells=len(rows),
            luminal_retained_genes=len(cols),
            archived_lum_raw=sha256(raw),
            luminal_max_abs_error_log1p_reuse=max(errors),
        )
    return receipt


def check_labels():
    path = DOWNLOADS / ANNOTATIONS
    assert sha256(path) == LABEL_HASH
    meta = pd.read_csv(path, sep="\t").set_index("sampleID")
    with np.load(CACHE / "mapping.npz") as m, np.load(OUT / "design.npz") as d:
        ids = m["ids"].ravel()
        rows = meta.loc[ids]
        np.testing.assert_array_equal(rows.batchID, [k.split("_id-")[0] for k in ids])
        np.testing.assert_array_equal(rows.batchID.str[1:3].astype(int), d["stage"].ravel())
        np.testing.assert_array_equal(rows.batchID.str[-1].astype(int), d["library"].ravel())
        return {"sampled_rows": len(ids), "unique_cells": len(np.unique(ids)), "annotation_hash": LABEL_HASH}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("start", type=Path)
    cli.add_argument("raw", type=Path)
    args = cli.parse_args()
    write_json(OUT / "transformation.json", {**verify(args.start, args.raw), **check_labels()})
