# Does a single log recover the androgen response loop?

**Increasing the sample to 4,400 cells did not make the 93-gene loop unusual among matched gene sets.** With one log and local PCA, 45, 50 and 54 of the 99 controls reached the target ring score at the three sample sizes. With the [archived two-step input](../all-stages/README.md), only 3, 5 and 13 did. Both inputs used the same cells and gene lists, without MAGIC.

Single log still recovered a recognizable response. At 1,100 cells the mean angle at castration day 28 was 151° from intact and the mean at regeneration day 28 was just 3° away. A coordinate can follow the treatment time course even when many other panels have comparably prominent loops.

## What the numbers mean

- The [ring score](../../../pilot150/TABLES.md#ring-score-and-decisions) measures how much the longest-lived loop stands out. With lifetimes in descending order and D the full cloud diameter, it is `(L₁ − L₂/2 − L₃/4 − …) / (D × √3 / 2)`. Each lifetime is the distance threshold at which a loop disappears minus the one at which it appears.
- **Ring before** and **ring after** are medians across three draws before and after local PCA smoothing. The remaining columns use the smoothed fits. **Control median** is the median of the 99 control panels' three-draw medians. **Controls ≥ target** counts controls whose medians tie or exceed the androgen panel's median.
- **Nominal p** is the one-sided empirical value `(1 + count) / 100` for ring prominence relative to these matched panels. We compare each target with its own controls under the same preprocessing. There is no p-value here for stage order, a change in sample size or the difference between transforms.
- **Stage order** is the fraction of the 165 triples of the 11 stage mean angles in the expected circular order, allowing one direction reversal for the whole fit. Ties count half. **C28** and **R28** are the shortest angular distances to the intact mean on castration and regeneration day 28. At 180° the states are opposite, and at 0° they coincide. Each entry gives the median across draws.

| Genes | Cells | Input | Ring before | Ring after | Control median | Controls ≥ target | Nominal p | Stage order | C28 | R28 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 93 | 1,100 | Single log | 0.005 | 0.102 | 0.096 | 45/99 | 0.46 | 73.9% | 151° | 3° |
| 93 | 1,100 | Archived two-step | 0.010 | 0.310 | 0.113 | 3/99 | 0.04 | 84.8% | 154° | 21° |
| 93 | 2,200 | Single log | 0.007 | 0.072 | 0.076 | 50/99 | 0.51 | 83.6% | 143° | 4° |
| 93 | 2,200 | Archived two-step | 0.007 | 0.284 | 0.105 | 5/99 | 0.06 | 84.8% | 146° | 18° |
| 93 | 4,400 | Single log | 0.005 | 0.062 | 0.067 | 54/99 | 0.55 | 78.2% | 149° | 12° |
| 93 | 4,400 | Archived two-step | 0.004 | 0.209 | 0.103 | 13/99 | 0.14 | 84.8% | 144° | 19° |
| 29 | 1,100 | Single log | 0.006 | 0.054 | 0.081 | 63/99 | 0.64 | 79.4% | 149° | 5° |
| 29 | 1,100 | Archived two-step | 0.014 | 0.212 | 0.088 | 7/99 | 0.08 | 89.1% | 163° | 3° |
| 29 | 2,200 | Single log | 0.008 | 0.054 | 0.063 | 53/99 | 0.54 | 73.9% | 137° | 3° |
| 29 | 2,200 | Archived two-step | 0.004 | 0.156 | 0.069 | 17/99 | 0.18 | 89.1% | 140° | 7° |
| 29 | 4,400 | Single log | 0.006 | 0.075 | 0.054 | 35/99 | 0.36 | 83.6% | 149° | 6° |
| 29 | 4,400 | Archived two-step | 0.009 | 0.180 | 0.069 | 7/99 | 0.08 | 89.1% | 136° | 11° |

![Ring scores of the targets and all matched controls after local PCA, with stage order and nominal p-values](figures/comparison.png)

In all 18 paired draws across both panel sizes and all three sample sizes, the archived input yielded a higher smoothed ring score. Its stage order was higher in 16, equal in one and lower in one. The 29-gene single-log panel improved from 63 to 35 controls reaching the target as the sample grew. The smallest nominal p for that panel was still 0.36. See the [draw-level results](observed.csv) and [both inputs before and after smoothing](comparison.csv).

**Interpretation.** The archived 93-gene, 1,100-cell analysis remains an exploratory reference. Just two controls separate p = 0.04 and 0.06. We already knew the earlier results, the three draws overlap, and several preprocessing and sample-size choices have been considered. The nominal values are unadjusted. They cannot establish an optimal sample size or confirm enrichment after selection. This pilot stops with the paired comparison in the [design](DESIGN.md).

## What changed in the geometry?

![First draw of 93 androgen genes. Paired smoothed PC clouds and persistence diagrams at 1,100, 2,200 and 4,400 cells](figures/local-93-49001.png)

The red path is one representative of the longest-lived loop. The red point marks its birth and death in the H₁ diagram. Greater distance above the diagonal means a longer lifetime. Each three-dimensional cloud has its own PCA basis and display scale. Diagram axes match within each row. The first draw was specified in advance.

**A long extension of the single-log cloud partly explains its smaller score.** In a [post hoc check](diameters.csv), we divided the largest distance between vertices of the red path by the largest distance between any two cells. Across the nine smoothed 93-gene fits the median ratio was 0.485 with one log and 0.942 with the archived input. A castration day 14 cell was at one end of the full diameter in all 18 single-log fits across both panels, and in nine archived fits.

The numerator of the ring score divided by the path's own diameter was also smaller with single log in seven of nine 93-gene comparisons. The full cloud diameter explains only part of the gap. The representative path is not unique. This check did not change the score or remove any cells.

| Panel | Local PCA | Draw 49001 | Draw 49002 | Draw 49003 |
|---|---|---|---|---|
| 93 genes | Before | [Clouds and H₁](figures/log-93-49001.png) | [Clouds and H₁](figures/log-93-49002.png) | [Clouds and H₁](figures/log-93-49003.png) |
| 93 genes | After | [Clouds and H₁](figures/local-93-49001.png) | [Clouds and H₁](figures/local-93-49002.png) | [Clouds and H₁](figures/local-93-49003.png) |
| 29 genes | Before | [Clouds and H₁](figures/log-29-49001.png) | [Clouds and H₁](figures/log-29-49002.png) | [Clouds and H₁](figures/log-29-49003.png) |
| 29 genes | After | [Clouds and H₁](figures/local-29-49001.png) | [Clouds and H₁](figures/local-29-49002.png) | [Clouds and H₁](figures/local-29-49003.png) |

## Paired design

1. **Cells.** We reused the [frozen samples and panels](../all-stages/design.npz) from 16,813 pooled L1, L2 and L3 prostate luminal cells. Each draw contains 50, 100 or 200 cells from each of 22 libraries across 11 stages. Within a draw, each larger sample contains the smaller one. The three largest draws contain 9,355 distinct cells altogether. The [design](DESIGN.md) included the two larger sizes before scoring single log.
2. **Expression.** For gene count c and total UMIs N over all 27,998 original features in a cell, the single-log matrix is `ln(1 + 10,000 × c / N)`. The archive starts from the same expression in base 2, a uniform change of units. It then normalizes those logged values across the 19,287 retained genes to a sum of 10,000 per cell and applies another natural log of one plus the result. We removed these last two operations together. Their individual contributions remain unknown. See the [source audit](../all-stages/transformation.json).
3. **Controls.** We kept all 93 eligible androgen genes and the nested 29 highly variable genes. The original 99 gene permutations preserve highly variable status and joint strata of mean expression and detection frequency among 12,982 eligible genes. Each variable was divided into 20 quantile bins within each highly variable status. The same permutations define both panel sizes. Matching used the archived layer, and we kept those lists fixed for the paired comparison. Some control genes overlap the targets.
4. **Geometry.** For every panel we centred the genes, fitted three principal components without variance scaling, and recorded the result before and after six local PCA steps. At each step, each cell moved halfway toward the Gaussian-weighted local centre in directions perpendicular to the leading local line. We recomputed the nearest 10% of cells at each step. Increasing sample size changed the neighbour count from 110 to 220 to 440, so this experiment cannot isolate cell number from neighbourhood size. We used neither global MAGIC nor density trimming.
5. **Coordinates.** We computed Vietoris–Rips H₁ over the field with three elements. For the target panels we used the midpoint of the longest-lived class and the weighted cHunter coordinate with k = 3 and α = 0.2. We verified one winding around a representative path and used only cells in its connected component for stage summaries. At least 99.7% of cells were supported in every single-log smoothed fit. Stage labels enter sampling and evaluation only. The [synthetic detection benchmark](../../../pilot150/RESULTS.md) uses the same geometric smoother with negative-binomial residuals as its expression input and a different null model.

The [matching check](matching.csv) shows how well the fixed lists transfer. Across the full cohort, mean single-log expression for the 93-gene target was 0.4074 versus a control median of 0.4068. Mean detection frequency was 43.05% versus 43.25%. For the 29-gene panel the corresponding values were 0.6323 versus 0.5939 and 49.04% versus 49.06%. Detection means the fraction of cells with a nonzero count for each gene, averaged across the panel.

## Data for reanalysis

- [Input fingerprints](inputs.json) and [abundance data](abundance.npz) record raw sources, mean single-log expression in the eligible gene order and whole-cell depths in the frozen draw order.
- [Scores](scores.csv.gz), [three-draw medians](medians.csv), [summary](summary.csv) and [paired comparison](comparison.csv) retain the unsmoothed (`log`) and smoothed (`local`) results. Control 0 is the target. [Six diagram archives](diagrams/) contain 3,600 single-log diagrams with 3,423,188 birth–death pairs. Keys are `p{genes}_{draw}_{cells}_{pipeline}_{control:03d}`.
- [Observed geometry](geometry.npz) preserves the 36 single-log target fits with point clouds, intervals, diameters, cocycles, solutions, coordinates, support masks and representative paths. The key prefix is the same up to the pipeline. Control coordinates were outside the design.
- [Cells](cells.csv.gz) contain the phase in turns and support for every sampled cell. [Stages](stages.csv) give the circular mean, its strength (mean unit-vector length) and its oriented position relative to intact. Library 0 pools both libraries. [Observed fits](observed.csv) include the original angles (`native`), an alternative ordering after spacing cell ranks evenly around the circle (`rank`), the shortest arc containing 90% of supported cells (`arc90_deg`), the proportion of path vertices from regeneration days 1–3 (`trace_early`) and the [cell-cycle marker diagnostics](../all-stages/README.md#how-much-does-global-magic-add).
- [Diameter audit](diameters.csv) includes path and full diameters, endpoint indices and stages, the lifetime contrast in the score numerator and its ratio to path diameter. Both transforms are included.

## Reproduce

Use the [pilot environment](../../../pilot150/README.md) and the [public GSE146811 inputs](../../../README.md) in `benchmarks/.run/downloads`. The two required files are `GSE146811_mmProstate10x_timecourse_rawCount.h5` and `GSE146811_mmProstate10x_full_sample_final.tsv.gz`. The single-log run uses the checked-in design and archived comparison results. From the repository root, run

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.androgen_single prepare
python -m benchmarks.enrichment.androgen_single grid --workers 5
python -m benchmarks.enrichment.androgen_single phases
python -m benchmarks.enrichment.androgen_single readout
python -m benchmarks.enrichment.androgen_single summary
```

To redraw the figures and check the scores, controls and geometry using the exported results alone, run

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.androgen_single_views
python -m benchmarks.enrichment.androgen_single_audit
python -m pytest -q benchmarks/enrichment/test_androgen_stages.py
```
