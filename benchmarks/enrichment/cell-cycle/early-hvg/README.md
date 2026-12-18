# Early-regeneration cell-cycle geometry

The 48- and 71-gene panels show a prominent loop after local PCA smoothing. The 251-gene panel has a branch and more competing structure. This is an exploratory comparison of preprocessing choices on the same cells. The VeloCycle sets supply gene names. We did not fit a VeloCycle model in this comparison.

[All cells](full.png) · [Balanced sample 1](49001.png) · [Balanced sample 2](49002.png) · [Balanced sample 3](49003.png) · [Scores](scores.csv) · [Genes](panels.csv) · [Coordinates and intervals](geometry.npz)

![Before and after smoothing, with paired persistence diagrams](full.png)

[Regeneration day and the cell-cycle coordinate](phase/README.md) · [Matched gene-set test on the early window](matched/README.md) · [All-stage planning note](matched/ALL_STAGES_PLAN.md)

## Reading the results

Each persistence point represents a loop in the three-dimensional cloud. Birth and death are the distances where that loop appears and disappears in the Vietoris–Rips filtration. The diamond identifies the longest lifetime, death minus birth. A high [ring score](../../../pilot150/TABLES.md#ring-score-and-decisions) means that the leading loop stands out relative to other loops and to the diameter of the cloud. The diameter is the largest pairwise distance. For lifetimes sorted from longest to shortest, subtract half of the second, a quarter of the third and so on from the first, then divide by the diameter times √3/2. Scores are descriptive. They provide neither a calibrated significance level nor a measure of phase accuracy.

| Panel | Early HVGs | All 6,065 before | All 6,065 after | Median of 3 samples before | Median of 3 samples after |
|---|---:|---:|---:|---:|---:|
| Small | 48 | 0.011 | 0.291 | 0.029 | 0.231 |
| Medium | 71 | 0.019 | 0.237 | 0.020 | 0.236 |
| Large | 251 | 0.015 | 0.108 | 0.018 | 0.175 |

Scores increased in all nine balanced comparisons. In sample 2 the 251-gene score changed only from 0.018 to 0.024. These samples overlap and reuse the same feature selection. Their purpose is to check sensitivity to cell sampling. Comparisons with the full cohort also change library weights and neighbourhood size.

The cloud colours show mean log expression of 17 S-phase markers minus that of 26 G2/M markers. Orange denotes higher G2/M expression and blue higher S expression, with saturation at ±0.25. We excluded every gene in any of the three fits from the Regev marker lists. These markers can covary with the fitted genes. They provide biological context without supplying true phase labels. The camera and scales are paired within each row. Each panel has its own PCA basis, whose axes can change sign.

## Analysis

1. Use the archived Karthaus luminal log-expression layer normalized to 10,000 counts per cell before MAGIC. Restrict to castration day 28 and regeneration days 1, 2, 3 and 7, giving 6,065 cells from ten libraries. Keep all cells, including repeated coordinates.
2. Calculate highly variable genes (HVGs) on all 19,287 available genes using the original Scanpy Seurat defaults. This gives 2,496 early HVGs. For comparison the same procedure across all 17,444 cells gives 2,359 global HVGs. Intersect the early HVGs with each VeloCycle human gene set after applying the original human-to-mouse dictionary. The count-residual pilot used a separate frequency screen that would omit five of the 251 genes. This comparison keeps all of them.
3. Fit PC1–3 using centred, unscaled log expression. Repeat separately on the original three samples of 500 cells (50 cells per library). Use exactly the same cells for every panel and state within a sample.
4. Apply six simultaneous updates with each point moving halfway toward the Gaussian-weighted neighbourhood mean along the directions perpendicular to the first local PC. Recompute neighbours at every step using the floor of 10% of cell count, hence 606 or 50 neighbours. There is no global diffusion, density trimming or post-smoothing PCA.
5. Compute all positive-lifetime H₁ intervals over the field of three elements using Euclidean distances in the 3D coordinates, with single-precision distances for persistence. Each stored trace uses the birth edge and a path of earlier edges. Verify nonzero pairing with the leading cocycle. If multiple edges have the same birth distance, inspect each in row order and use the first verified path. Traces illustrate one representative per cloud. The leading classes before and after may differ.

## Reproduction and saved arrays

The pinned environment and the [androgen preparation](../../androgen-pilot/README.md) provide the three original sample ID lists. Supply the archived pre-HVG lum_raw.h5ad and h2m_dict.npy. The input hashes and saved gene list are checked in the script. The plots and consistency tests can also be rerun directly from the saved outputs.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.early_hvg "$LUM_RAW" "$ORTHOLOGS"
python -m benchmarks.enrichment.early_hvg_plot
python -m pytest -q benchmarks/enrichment/test_early_hvg.py
```

In `geometry.npz`, the arrays named `{panel}_{sample}_{state}` contain the coordinates. Use Small, Medium or Large, then full, 49001, 49002 or 49003, then before or after. Append `_h` for the full birth and death diagram or `_trace` for indices into that cloud. The sample-specific `_rows` arrays index the early cohort in archive order. The arrays `stage`, `library`, `s` and `g2m` follow that order, and the `_genes` arrays identify panel genes and colouring markers. Cell IDs stay in the ignored analysis folder. The score file includes the birth and death of the longest interval, the two largest lifetimes, the interval count, diameter and neighbourhood size. Tests compare all 18 balanced-sample diagrams against Ripser and check that each corresponding trace pairs nontrivially with its leading cocycle.
