"""Add a paired L1/L2/L3 prostate sensitivity without changing the frozen L1 campaign."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .geo_counts import COUNT_HASH, extract
from .prostate import ANNOTATIONS, COUNTS, LABEL_HASH, PANEL_HASH, balanced_indices, gene_symbols, labels
from .run import CORE, MOUSE, tasks
from .storage import INPUTS, WORK, save_task, sha256, write_json

TYPES = ("Epi_Luminal_1", "Epi_Luminal_2Psca", "Epi_Luminal_3Foxi1")
METHODS = (*CORE, "dpt")


def population(frame):
    libs = labels(frame)[["batchID", "stage", "library"]].drop_duplicates()
    all_lum = frame.loc[frame.predType.isin(TYPES), ["sampleID", "batchID", "predType"]]
    both = all_lum.merge(libs, on="batchID", how="inner", validate="many_to_one")
    both["subtype"] = both.predType.map({v: i + 1 for i, v in enumerate(TYPES)})
    if not (both.sampleID.str.split("_id-").str[0] == both.batchID).all():
        raise ValueError("Luminal barcode/library mismatch")
    return both.sort_values("sampleID").reset_index(drop=True)


def paired_draw(frame, seed, n=50):
    """Thin a uniform L1 sample conditionally on an independent hypergeometric draw."""
    l1 = np.flatnonzero(frame.subtype.to_numpy() == 1)
    primary = l1[balanced_indices(frame.iloc[l1], seed, n)]
    pooled = primary.copy()
    # Independent from the L1 selection and the model-initialization streams.
    rng = np.random.default_rng([seed, 83091])
    sub = frame.subtype.to_numpy()
    strata = frame.batchID.to_numpy()
    rows = []
    for lib, indices in frame.groupby("batchID", sort=True).indices.items():
        slots = np.flatnonzero(strata[primary] == lib)
        if len(slots) != n:
            raise ValueError("Unbalanced L1 sample")
        candidates = indices[sub[indices] != 1]
        k = rng.hypergeometric(len(candidates), len(indices) - len(candidates), n)
        if k:
            replace = rng.choice(slots, k, replace=False)
            pooled[replace] = rng.choice(candidates, k, replace=False)
        rows.append(
            {
                "draw": seed,
                "batch": lib,
                "stage": int(frame.stage.iloc[indices[0]]),
                "library": int(frame.library.iloc[indices[0]]),
                "exchanged": int(k),
                **{f"available_l{i}": int((sub[indices] == i).sum()) for i in (1, 2, 3)},
                **{f"selected_l{i}": int((sub[pooled[slots]] == i).sum()) for i in (1, 2, 3)},
            }
        )
    if (
        not np.array_equal(strata[pooled], strata[primary])
        or len(np.unique(pooled)) != len(pooled)
        or not np.array_equal(pooled == primary, sub[pooled] == 1)
    ):
        raise ValueError("Invalid paired sample")
    return primary, pooled, rows


def prepare(parent):
    counts, ann = (parent / "downloads" / f for f in [COUNTS, ANNOTATIONS])
    if sha256(counts) != COUNT_HASH or sha256(ann) != LABEL_HASH:
        raise ValueError("Unexpected deposit")
    meta = pd.read_csv(ann, sep="\t")
    selected = population(meta)
    mapped, legacy, _ = gene_symbols()
    matrix, genes, depth, detected, receipt = extract(counts, meta, selected, mapped)
    passed = detected >= 200
    cohort = selected.loc[passed].reset_index(drop=True)
    matrix, depth = matrix[passed], depth[passed]
    names = np.asarray(genes)
    masks = {"prostate": np.ones(len(names), bool), "prostate_legacy": np.isin(names, legacy)}
    config = {
        "raw_sha256": COUNT_HASH,
        "annotations_sha256": LABEL_HASH,
        "panel_sha256": PANEL_HASH,
        "before_qc": selected.predType.value_counts().to_dict(),
        "after_qc": cohort.predType.value_counts().to_dict(),
        "receipt": receipt,
        "replacement_stream": 83091,
        "inputs": {},
        "libraries": [],
    }
    for key in tasks("prostate"):
        seed = int(key.rsplit("_", 1)[1])
        base, idx, records = paired_draw(cohort, seed)
        config["libraries"].extend(records)
        sample = cohort.iloc[idx]
        extra = {k: sample[k].to_numpy() for k in ("stage", "library", "subtype")}
        for panel, keep in masks.items():
            name = f"{panel}_{seed}"
            prior = parent / "inputs" / f"{name}.truth.npz"
            with np.load(prior) as truth:
                primary = cohort.iloc[base]
                if (
                    not np.array_equal(primary.sampleID, truth["ids"])
                    or len(truth["excluded_ids"])
                    or not all(np.array_equal(extra[k], truth[k]) for k in ("stage", "library"))
                ):
                    raise ValueError("L1 cohort changed " + name)
            save_task(
                name,
                matrix[idx][:, keep],
                ids=sample.sampleID.to_numpy(),
                genes=names[keep],
                depth=depth[idx],
                cell_info=extra,
            )
            config["inputs"][name] = {
                "parent_labels": sha256(prior),
                "features": sha256(INPUTS / f"{name}.npz"),
                "labels": sha256(INPUTS / f"{name}.truth.npz"),
            }
    write_json(INPUTS / "luminal.json", config)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fit", "score", "verify"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=20)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--parent", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action == "verify":
        from .luminal_results import verify

        verify()
        return
    if args.parent is not None:
        if WORK != (args.parent / "luminal").resolve() or WORK == args.parent.resolve():
            raise ValueError("Pooled fits require their own working directory")
        if args.action == "prepare":
            prepare(args.parent)
        elif args.action == "score":
            from .luminal_results import score

            score()
        else:
            raise ValueError("Unexpected child step")
        return
    # A separate process points the unchanged, source-hashed runner at the pooled inputs.
    folder = WORK / "luminal"
    if folder.resolve() == WORK:
        raise ValueError("Pooled and primary directories coincide")
    env = {**os.environ, "CHUNTER_WORK": str(folder)}
    if args.action == "fit":
        command = [
            "benchmarks.run",
            "--groups",
            *MOUSE,
            "--methods",
            *METHODS,
            "--start",
            str(args.start),
            "--stop",
            str(args.stop),
            "--stride",
            str(args.stride),
        ]
    else:
        command = ["benchmarks.luminal", args.action, "--parent", str(WORK)]
    subprocess.run([sys.executable, "-u", "-m", *command], env=env, check=True)


if __name__ == "__main__":
    cli()
