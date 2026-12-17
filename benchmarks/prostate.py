"""Make time-blinded L1 panels with the same stage-stratified draw before shared QC."""

import hashlib

import numpy as np
import pandas as pd

from .regeneration import STAGES
from .run import tasks
from .storage import DOWNLOADS, HERE, INPUTS, save_task, sha256, write_json

ANNOTATIONS = "GSE146811_mmProstate10x_full_sample_final.tsv.gz"
COUNTS = "GSE146811_mmProstate10x_timecourse_rawCount.h5"
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE146nnn/GSE146811/suppl/"
LABEL_HASH = "ae397d0bd9d3b75efbebb52416f609b79e999eafe6a1fd8451e3168638440a53"
PANEL = HERE / "panels" / "androgen_mouse.tsv"
PANEL_HASH = "e4b25025a57ffeed75f6edb493b911249ed0c684158ee59fd781b89131716cc4"
BATCHES = (
    "intact",
    "Cast_Day1",
    "Cast_Day7",
    "Cast_Day14",
    "Cast_Day28",
    "Regen_Day1",
    "Regen_Day2",
    "Regen_Day3",
    "Regen_Day7",
    "Regen_Day14",
    "Regen_Day28",
)


def labels(frame):
    """Identify the 22 specified libraries by exact IDs before any count extraction."""
    if not frame.sampleID.is_unique or frame.sampleID.isna().any():
        raise ValueError("Nonunique annotations")
    lookup = {f"T{i:02d}_{batch}_{lib}": (i, lib) for i, batch in enumerate(BATCHES) for lib in (1, 2)}
    mask = (frame.predType == "Epi_Luminal_1") & frame.batchID.isin(lookup)
    target = frame.loc[mask, ["sampleID", "batchID"]].sort_values("sampleID").reset_index(drop=True)
    if set(target.batchID) != set(lookup):
        raise ValueError("Incomplete time course")
    if not (target.sampleID.str.split("_id-").str[0] == target.batchID).all():
        raise ValueError("Sample and batch IDs disagree")
    target["stage"], target["library"] = zip(*(lookup[b] for b in target.batchID))
    return target


def balanced_indices(frame, seed, n=50):
    rng = np.random.default_rng(seed)
    pools = frame.groupby(["stage", "library"], sort=True).indices
    if len(pools) != 22 or min(map(len, pools.values())) < n:
        raise ValueError("Insufficient observations for balanced sampling")
    subset = np.concatenate([rng.choice(pools[i, j], n, replace=False) for i in range(11) for j in (1, 2)])
    return rng.permutation(subset)


def gene_symbols():
    if sha256(PANEL) != PANEL_HASH:
        raise ValueError("Changed androgen panel")
    genes = pd.read_csv(PANEL, sep="\t")
    digest = hashlib.sha256("|".join(sorted(genes.human)).encode()).hexdigest()
    if digest != "a4f47596c0d5bd82ae68ebba04787f9e13d674a5cf3b7af40d72c91066b8c6dc":
        raise ValueError("Different human gene set")
    mapped = genes.mouse.dropna().tolist()
    subset = genes.loc[genes.legacy_subset == 1, "mouse"].tolist()
    if len(set(mapped)) != 98 or len(set(subset)) != 29 or not set(subset) <= set(mapped):
        raise ValueError("Inconsistent gene mapping")
    return mapped, subset, digest


def prepare():
    from .geo_counts import COUNT_HASH, extract

    counts, metadata = DOWNLOADS / COUNTS, DOWNLOADS / ANNOTATIONS
    if sha256(metadata) != LABEL_HASH or sha256(counts) != COUNT_HASH:
        raise ValueError("Unexpected GEO input")
    meta = pd.read_csv(metadata, sep="\t")
    selected = labels(meta)
    mapped, legacy, digest = gene_symbols()
    panel, genes, depth, detected, receipt = extract(counts, meta, selected, mapped)
    if panel.shape != (len(selected), len(genes)) or not set(legacy) <= set(genes):
        raise ValueError("Missing panel columns or misaligned cells")
    # Use total raw library depth, without imputation, landmarking or density filtering.
    passed = detected >= 200
    cohort = selected.loc[passed].reset_index(drop=True)
    panel, depth = panel[passed], depth[passed]
    config = {
        "raw_sha256": COUNT_HASH,
        "annotations_sha256": LABEL_HASH,
        "panel_sha256": PANEL_HASH,
        "source_human_genes_sha256": digest,
        "human": 100,
        "mapped": len(mapped),
        "legacy": legacy,
        "absent": sorted(set(mapped) - set(genes)),
        "stages": STAGES,
        "annotations": len(meta),
        "l1_all": int((meta.predType == "Epi_Luminal_1").sum()),
        "l1_selected": len(selected),
        "l1_after_qc": len(cohort),
        "before_qc": selected.batchID.value_counts().sort_index().to_dict(),
        "after_qc": cohort.batchID.value_counts().sort_index().to_dict(),
        "min_detected": int(detected[passed].min()),
        "receipt": receipt,
    }
    symbols = np.asarray(genes)
    masks = {"prostate": np.ones(len(symbols), bool), "prostate_legacy": np.isin(symbols, legacy)}
    for key in tasks("prostate"):
        seed = int(key.rsplit("_", 1)[1])
        ix = balanced_indices(cohort, seed)
        sample = cohort.iloc[ix]
        info = {k: sample[k].to_numpy() for k in ("stage", "library")}
        for group, keep in masks.items():
            save_task(
                f"{group}_{seed}",
                panel[ix][:, keep],
                ids=sample.sampleID.to_numpy(),
                genes=symbols[keep],
                depth=depth[ix],
                cell_info=info,
            )
    write_json(INPUTS / "prostate.json", config)


if __name__ == "__main__":
    prepare()
