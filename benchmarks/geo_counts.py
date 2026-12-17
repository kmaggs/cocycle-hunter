"""Validate and extract the public 10x CSC matrix in GSE146811 with bounded memory."""

import zlib

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

COUNT_HASH = "53538f3601e86531032f0cab09606453e45f3161aa4bc8d31289d1aa5a827d1c"


def blocks(dataset, lengths):
    """Stream the one DEFLATE chunk in each of /matrix/data and /matrix/indices.

    Each HDF5 hyperslab read otherwise expands the entire chunk (1.76 GB for
    counts alone). HDF5 supplies the exact offset and filter metadata. Limit
    each inflate call to the expected byte count for a block of cell columns.
    """
    props = dataset.id.get_create_plist()
    if (
        dataset.ndim != 1
        or dataset.chunks != dataset.shape
        or dataset.dtype.kind not in "iuf"
        or props.get_nfilters() != 1
        or props.get_filter(0)[0] != h5py.h5z.FILTER_DEFLATE
    ):
        raise ValueError("Expected a single gzip-compressed vector without additional filters")
    chunk = dataset.id.get_chunk_info_by_coord((0,))
    if chunk.filter_mask or chunk.byte_offset is None or sum(lengths) != dataset.size:
        raise ValueError("Invalid HDF5 storage or pointer lengths")
    decoder = zlib.decompressobj()
    remaining = int(chunk.size)
    with open(dataset.file.filename, "rb") as src:
        src.seek(chunk.byte_offset)

        def fetch():
            nonlocal remaining
            if decoder.unconsumed_tail:
                return decoder.unconsumed_tail
            data = src.read(min(remaining, 2**17))
            if not data:
                raise ValueError("Truncated compressed data")
            remaining -= len(data)
            return data

        for n in lengths:
            expected = int(n) * dataset.dtype.itemsize
            data = bytearray()
            while len(data) < expected:
                if decoder.eof:
                    raise ValueError("Short decompressed vector")
                data.extend(decoder.decompress(fetch(), expected - len(data)))
            yield np.frombuffer(data, dtype=dataset.dtype)
        # Also verify the zlib checksum and ensure no data follow the expected array.
        while not decoder.eof:
            if decoder.decompress(fetch(), 1):
                raise ValueError("Long decompressed vector")
        if remaining or decoder.unused_data:
            raise ValueError("Trailing compressed data")


def extract(counts, meta, selected, mapped, batch=512):
    """Return integers for the requested cells in exactly the annotation order."""
    with h5py.File(counts, "r") as h5:
        g = h5["matrix"]
        genes, cells = map(int, g["shape"][:])
        barcodes = pd.Index(g["barcodes"].asstr()[:])
        names = pd.Index(g["features/name"].asstr()[:])
        genes_id = pd.Index(g["features/id"].asstr()[:])
        if (
            len(names) != genes
            or len(genes_id) != genes
            or not genes_id.is_unique
            or not (g["features/genome"].asstr()[:] == "mm10").all()
            or not (g["features/feature_type"].asstr()[:] == "Gene Expression").all()
        ):
            raise ValueError("Unexpected gene annotations")
        if (
            len(barcodes) != cells
            or not barcodes.is_unique
            or not meta.sampleID.is_unique
            or set(barcodes) != set(meta.sampleID)
            or not selected.sampleID.is_unique
        ):
            raise ValueError("Inconsistent cell identifiers")
        target = pd.Index(selected.sampleID)
        positions = target.get_indexer(barcodes)
        if (positions >= 0).sum() != len(target) or not len(target):
            raise ValueError("Missing selected cells")
        symbols = [name for name in mapped if name in names]
        if not symbols or len(set(mapped)) != len(mapped) or set(symbols).intersection(names[names.duplicated()]):
            raise ValueError("Missing or ambiguous target features")
        columns = np.asarray([names.get_loc(name) for name in symbols])
        ptr = g["indptr"][:].astype(np.int64)
        if (
            ptr.shape != (cells + 1,)
            or ptr[0] != 0
            or (np.diff(ptr) <= 0).any()
            or ptr[-1] != g["indices"].size
            or ptr[-1] != g["data"].size
        ):
            raise ValueError("Invalid CSC pointers or empty cell")
        cuts = list(range(0, cells, batch)) + [cells]
        lengths = np.diff(ptr[cuts]).tolist()
        idx = blocks(g["indices"], lengths)
        vals = blocks(g["data"], lengths)
        panel = np.zeros((len(target), len(symbols)), np.int32)
        depth = np.zeros(len(target), np.int64)
        detected = np.zeros(len(target), np.int32)
        umi = 0
        # Compressed gene-by-cell columns are CSR rows of the transposed matrix.
        for start, stop, index, raw in zip(cuts[:-1], cuts[1:], idx, vals, strict=True):
            if index.dtype.kind not in "iu" or index.min() < 0 or index.max() >= genes:
                raise ValueError("Invalid CSC indices")
            if (
                not np.isfinite(raw).all()
                or (raw <= 0).any()
                or raw.max() > np.iinfo(np.int32).max
                or not np.array_equal(raw, np.floor(raw))
            ):
                raise ValueError("Expected positive integral UMIs")
            values = raw.astype(np.int32)
            umi += int(values.sum(dtype=np.int64))
            local = ptr[start : stop + 1] - ptr[start]
            matrix = csr_matrix((values, index, local), shape=(stop - start, genes))
            if not matrix.has_canonical_format:
                raise ValueError("Unexpected duplicate or unsorted indices")
            rows = positions[start:stop]
            keep = rows >= 0
            out = rows[keep]
            if len(out):
                panel[out] = matrix[keep][:, columns].toarray()
                depth[out] = np.add.reduceat(values, local[:-1], dtype=np.int64)[keep]
                detected[out] = np.diff(local)[keep]
        if (detected <= 0).any() or (panel.sum(1) > depth).any() or (depth < detected).any():
            raise ValueError("Inconsistent expression totals")
        receipt = {
            "genes": genes,
            "cells": cells,
            "nonzero": int(ptr[-1]),
            "total_umi": umi,
            "matched_barcodes": len(barcodes),
            "selected_barcodes": len(target),
            "selected_umi": int(depth.sum()),
            "selected_nonzero": int(detected.sum()),
            "selected_panel_umi": int(panel.sum()),
            "distinct_symbols": int(names.nunique()),
            "ambiguous_panel_symbols": 0,
        }
    return panel, symbols, depth, detected, receipt
