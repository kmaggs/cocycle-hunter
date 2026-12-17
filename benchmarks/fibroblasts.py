"""Build blinded Capolupo marker folds directly from the paired RNA layers."""

import gzip
import shutil

import h5py
import numpy as np
from scipy.sparse import csr_matrix

from .storage import DOWNLOADS, INPUTS, ROOT, save_task, sha256, write_json

FILENAME = "capolupo_fibroblasts_cycling.h5ad"
UPSTREAM = f"https://zenodo.org/records/12517650/files/{FILENAME}.gz"
COMPRESSED = "9261514e2ac2d4a5f49605f341a98991bc392864605210104c7a95741ea78d34"
EXPECTED = "4c56bac64b2e2ef7deb6d6501e7b236a133288e33d87fcc76b55ada6b35fce65"
DATA = ROOT / "examples" / "Capolupo" / "data"
MARKERS = DATA / "regev_lab_cell_cycle_genes.txt"
ANCHORS = ("TYMS", "RRM2", "CDC45", "CLSPN", "BIRC5", "CDC20", "CCNB2", "TOP2A")
ALIASES = (("MLF1IP", "CENPU"), ("FAM64A", "PIMREG"), ("HN1", "JPT1"))


def raw_data():
    path = DATA / FILENAME
    if not path.exists() or sha256(path) != EXPECTED:
        path = DOWNLOADS / FILENAME
        if not path.exists():
            archive = DOWNLOADS / f"{FILENAME}.gz"
            if sha256(archive) != COMPRESSED:
                raise ValueError("Unexpected Capolupo archive")
            temp = path.with_suffix(".partial")
            with gzip.open(archive) as source, temp.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            temp.replace(path)
    if sha256(path) != EXPECTED:
        raise ValueError("Unexpected Capolupo data")
    return path


def layer(group):
    if group.attrs["encoding-type"] != "csr_matrix":
        raise ValueError("Expected CSR encoding")
    return csr_matrix(tuple(group[k][:] for k in ("data", "indices", "indptr")), shape=group.attrs["shape"])


def expand_aliases(symbols):
    result = set(symbols)
    for pair in ALIASES:
        if result.intersection(pair):
            result.update(pair)
    return result


def partitions(classes, eligible):
    """Fixed stratification by marker class, independent of expression after eligibility."""
    rng = np.random.default_rng(39001)
    folds = [[] for _ in range(5)]
    for label in ("S", "G2M"):
        candidates = [g for g in classes if classes[g] == label and g in eligible and g not in ANCHORS]
        for group, chunk in zip(folds, np.array_split(rng.permutation(candidates), 5)):
            group.extend(chunk.tolist())
    return folds


def prepare():
    from velocycle.utils import get_cycling_gene_set

    if sha256(MARKERS) != "eb666ba4f7b7a8b2845e1586d42687feaf813e9fa1fdadba89dacd4093411ac0":
        raise ValueError("Unexpected marker list")
    classes = {gene: "S" if i < 43 else "G2M" for i, gene in enumerate(MARKERS.read_text().split())}
    large = set(get_cycling_gene_set(size="Large", species="Human"))
    with h5py.File(raw_data(), "r") as data:
        ids, genes = [data[f"{k}/_index"].asstr()[:].astype(str) for k in ("obs", "var")]
        S, U = [layer(data[f"layers/{k}"]) for k in ("spliced", "unspliced")]
    if S.shape != U.shape or S.shape != (len(ids), len(genes)) or len(set(genes)) != len(genes):
        raise ValueError("Capolupo layer or ID mismatch")
    n = len(ids)
    keep = ((S > 0).sum(0) >= int(n * 0.10)) & (S.mean(0) > 0.3) & (U.mean(0) > 0.1)
    eligible = set(genes[np.asarray(keep).ravel()])
    if not set(ANCHORS) <= eligible:
        raise ValueError("Missing orientation genes")
    lookup = {gene: i for i, gene in enumerate(genes)}
    folds = partitions(classes, eligible)
    cell_folds = np.random.default_rng(39002).permutation(n) % 5
    rows = np.random.default_rng(39003).permutation(n)
    S, U = S[rows], U[rows]
    anchor_columns = [lookup[g] for g in ANCHORS]
    config = {
        "cells": n,
        "genes": len(genes),
        "eligible": len(eligible),
        "source_sha256": EXPECTED,
        "markers_sha256": sha256(MARKERS),
        "markers": classes,
        "unavailable": sorted(set(classes) - eligible),
        "anchors": ANCHORS,
        "large_eligible": len(large & eligible),
        "folds": folds,
        "panels": {},
    }
    for f, test in enumerate(folds):
        blocked = expand_aliases(set(test).union(ANCHORS))
        depth_genes = eligible - blocked
        train = depth_genes.intersection(classes)
        target = [lookup[g] for g in test]
        depth_columns = sorted(lookup[g] for g in depth_genes)
        depth, udepth = [np.asarray(z[:, depth_columns].sum(1)).ravel() for z in (S, U)]
        for name, panel in (("cap", train), ("cap_large", large & depth_genes)):
            cols = np.array(sorted(lookup[g] for g in panel))
            prior = np.isin(genes[cols], sorted(train))
            key = f"{name}_{39001 + f}"
            config["panels"][key] = {
                "excluded": sorted(blocked),
                "depth_genes": len(depth_genes),
                "training_prior": sorted(train & panel),
                "validation": test,
            }
            if blocked & panel or len(train & panel) < 3:
                raise ValueError("Invalid training panel")
            save_task(
                key,
                S[:, cols].toarray(),
                U=U[:, cols].toarray(),
                prior=prior,
                ids=ids[rows],
                genes=genes[cols],
                depth=depth,
                udepth=udepth,
                cell_info={
                    "folds": cell_folds[rows],
                    "validation_s": S[:, target].toarray(),
                    "validation_u": U[:, target].toarray(),
                    "orientation": S[:, anchor_columns].toarray(),
                },
            )
    write_json(INPUTS / "cap.json", config)


if __name__ == "__main__":
    prepare()
