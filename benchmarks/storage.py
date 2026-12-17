"""Files for reproducible runs. All large/raw files stay in the ignored working directory."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = Path(os.environ.get("CHUNTER_WORK", HERE / ".run")).resolve()
DOWNLOADS = WORK / "downloads"
INPUTS = WORK / "inputs"
FITS = WORK / "fits"
OUT = Path(os.environ.get("CHUNTER_OUT", HERE / "results")).resolve()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_npz(path, **fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **fields)
    temp.replace(path)


def write_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def integers(x):
    if not np.all(np.isfinite(x) & (x >= 0) & (x == np.floor(x)) & (x <= np.iinfo(np.int32).max)):
        raise ValueError("Expected nonnegative integer counts")
    return np.asarray(x, dtype=np.int32)


def save_task(key, S, *, ids, genes, depth=None, udepth=None, U=None, prior=None, cell_info=None, gene_info=None):
    """Apply shared QC, keeping hidden truth in a separate file from model inputs."""
    S = integers(S)
    ids, genes = np.asarray(ids, dtype=str), np.asarray(genes, dtype=str)
    n, g = S.shape
    if len(set(ids)) != n or len(set(genes)) != g or len(ids) != n or len(genes) != g:
        raise ValueError("Nonunique or misaligned identifiers")
    if U is not None:
        U = integers(U)
        if U.shape != S.shape:
            raise ValueError("RNA layers do not match")
    rows = np.ones(n, bool)
    while True:
        cols = ((S[rows] > 0).sum(0) >= 3) & (np.ptp(S[rows], axis=0) > 0)
        new_rows = S[:, cols].sum(1) > 0
        if np.array_equal(rows, new_rows):
            break
        rows = new_rows
    if rows.sum() < 10 or cols.sum() < 4:
        raise ValueError("Insufficient data after shared QC")
    counts = S[rows][:, cols]
    norm = counts.sum(1) if depth is None else np.asarray(depth)[rows]
    if np.any(norm <= 0) or not np.all(np.isfinite(norm)):
        raise ValueError("Invalid size factors")
    features = {"S": counts, "depth": norm, "prior": (np.ones(g, bool) if prior is None else np.asarray(prior))[cols]}
    if udepth is not None:
        features["udepth"] = np.asarray(udepth)[rows]
    if U is not None:
        features["U"] = U[rows][:, cols]
    label = {"ids": ids[rows], "genes": genes[cols], "excluded_ids": ids[~rows], "excluded_genes": genes[~cols]}
    for name, arr in (cell_info or {}).items():
        label[name] = np.asarray(arr)[rows]
    for name, arr in (gene_info or {}).items():
        label[name] = np.asarray(arr)[cols]
    if any(value.dtype.hasobject for value in (*features.values(), *label.values())):
        raise ValueError("Object arrays are not portable")
    save_npz(INPUTS / f"{key}.truth.npz", **label)
    save_npz(INPUTS / f"{key}.npz", **features)
    print(f"{key} {n} x {g} -> {counts.shape}", flush=True)
