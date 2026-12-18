# Androgen response through castration and regeneration

**The archived log expression and local PCA recover a prominent loop without global MAGIC.** On 93 androgen genes and 1,100 cells, three of 99 matched gene sets had a loop at least as prominent. The same 93 genes and cells gave much weaker loops with count residuals. Increasing the sample to 4,400 cells did not improve median stage order or separation from controls. The historical 29-gene subset separated most consistently from controls when the global graph was used.

This [planned pilot](DESIGN.md) tests one known pathway. The three cell draws overlap and we have explored multiple preprocessing choices. Treat these results as diagnostics. No full enrichment screen or change to the main benchmark follows from them.

See the [single-log comparison on the same cells and control lists](../single-log/README.md) for the effect of removing the second normalization and log.

## Local PCA without MAGIC

The **ring score** measures the prominence of the longest-lived loop relative to other loops and the cloud diameter. Higher is stronger. **Controls ≥ target** counts matched panels with an equal or higher median ring score. The **nominal p-value** is (count + 1) / 100. **Stage order** is the fraction of the 165 possible triples of the 11 stage means encountered in chronological order around the circle, allowing one global direction reversal. Each entry summarizes three balanced draws. The last two columns give shortest angular distances from the intact mean. On a circle, 180° is opposite intact and 0° is a return to intact.

| Genes | Cells | Ring before | Ring after | Control median after | Controls ≥ target after | Nominal p | Stage order after | Castration day 28 | Regen day 28 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 29 | 1,100 | 0.014 | 0.212 | 0.088 | 7/99 | 0.08 | 89.1% | 163° | 3° |
| 29 | 2,200 | 0.004 | 0.156 | 0.069 | 17/99 | 0.18 | 89.1% | 140° | 7° |
| 29 | 4,400 | 0.009 | 0.180 | 0.069 | 7/99 | 0.08 | 89.1% | 136° | 11° |
| 93 | 1,100 | 0.010 | 0.310 | 0.113 | 3/99 | 0.04 | 84.8% | 154° | 21° |
| 93 | 2,200 | 0.007 | 0.284 | 0.105 | 5/99 | 0.06 | 84.8% | 146° | 18° |
| 93 | 4,400 | 0.004 | 0.209 | 0.103 | 13/99 | 0.14 | 84.8% | 144° | 19° |

Five of six paired comparisons had a lower ring score at 4,400 than at 1,100 cells. The number of neighbours also changed from 110 to 440. This checks increasing sample size at a fixed neighbourhood fraction. It cannot separate cell number from bandwidth. Draw 3 with 93 genes and 4,400 cells had just 70.3% stage order, with 90% of its supported cells compressed into 146°. The median obscures this failure.

![Sample 1. The top row uses 29 androgen genes, the bottom row 93. Each projected 3D cloud is accompanied by its persistence diagram.](figures/clouds-49001-1100.png)

The red line traces one representative of the longest-lived loop. The diamond identifies its birth and death distances. A longer vertical distance above the diagonal means a longer lifetime. Each frame fits its own cloud, and each gene panel has its own PCA basis. The example was fixed as draw 49001 before scoring. For the 93-gene local fit, the three ring scores were 0.377, 0.310 and 0.192. The first image shows the strongest of these three.

## What changed in the inputs?

The archived `lum_raw.h5ad` layer `log1p_10k` has **two normalization and log steps**. For each cell, let `c` be a gene's UMI count and `N` the cell's UMI total across all 27,998 original columns.

1. The source matrix already contains `z = log₂(1 + 10,000 × c / N)`. The historical layer called `raw_counts` is a subset of this matrix.
2. After filtering, divide each z by the sum of z over the 19,287 retained genes of that cell. The pre-MAGIC layer is `ln(1 + 10,000 × z / sum(z))`. This happens before the pathway subset.
3. For each draw and gene set, centre the genes without scaling them to unit variance. Fit three principal components. In the local-only case no global graph enters the geometry.
4. For six passes, compute the nearest 10% of the sample in the current three-dimensional cloud. Weight neighbours by a Gaussian with width equal to the distance of the furthest selected neighbour. Estimate a local line from the leading eigenvector of their weighted covariance. Move each cell halfway toward the weighted centre in the plane perpendicular to that line. Update all cells together and recompute neighbours. No density trimming, jitter or label-based smoothing is used.

The [source audit](transformation.json) verified the first step against all 220,684,560 stored nonzeros in the public UMI matrix and the second against the 17,444-cell luminal archive. Maximum absolute discrepancies were 9.75 × 10⁻⁷ or less and 4.40 × 10⁻⁷ or less, respectively. It also verified stage and library labels against the original annotation file for all 13,200 row selections (9,355 distinct cells) in the three largest draws.

On the **same 93 genes and 1,100-cell samples**, the [earlier pilot](../README.md) obtained median smoothed scores of 0.0157 with pooled whole-transcriptome Pearson residuals and 0.0664 with the synthetic count adjustment. The present input gives 0.310. The contrast supports sensitivity to the input transformation. It does not isolate the second normalization or log, and the previous control sets used different matching rules and 999 draws. The synthetic and biological workflows share the geometric smoother. Their expression transforms differ.

### Which part matches the synthetic benchmark?

| Step | [Synthetic ring detection](../../../pilot150/RESULTS.md) | Prostate local PCA without MAGIC |
|---|---|---|
| Expression | Gene-wise negative-binomial Pearson residuals, with a depth factor estimated from each panel | The two successive transforms above, using whole-cell totals before subsetting |
| Input geometry | Three centred PCs, with one uniform rescaling to match the reference cloud radius | Three centred PCs in their original units |
| Local smoothing | Six half-steps perpendicular to a local line, using 60 neighbours in a 600-cell sample | Same 10% rule and six half-steps, using 110, 220 or 440 neighbours |
| Ring score | Lifetime contrast divided by scaled diameter | Same score |
| Statistical reference | Shuffle cells independently within each gene and refit for each simulated dataset | Compare the three-draw median to those of other matched gene sets in the same cells |

As a [replay check](../../test_androgen_stages.py), we passed all 18 stored pre-smoothing prostate point clouds without MAGIC to the original [synthetic smoother](../../../pilot150/local.py). The maximum absolute difference from the stored smoothed coordinates was zero. The prostate implementation additionally handles coincident points. Uniform rescaling does not alter this diameter-normalized score. The separate 3,000-cell phase benchmark included a lighter primary setting with 5% neighbours and three passes. The match here is to the 600-cell detection recipe.

## How much does global MAGIC add?

![All observed ring scores and all matched controls, together with stage order and return angles](figures/comparison.png)

For 29 genes, 0, 1 and 1 of 99 matched panels reached the target score after global MAGIC and local PCA, in order of increasing cell count. For 93 genes, those counts were 11, 4 and 6. The 29-gene graph-assisted fit is a strong example of recovery conditional on shared transcriptome geometry. The local-only 93-gene fit is more direct evidence that the pathway carries the pattern after normalization. A 50-pathway analysis would need a single frozen rule for all pathways and their controls. Selecting the best recipe separately by pathway would distort the comparison.

**The marker check weakens the hypothesis that MAGIC simply suppresses the cell cycle.** On regeneration days 1–3, we used original log expression for 17 S-phase and 26 G2/M markers, all absent from the androgen panels and graph features. We centred marker means and coordinates within each of the six stage-by-library groups. We measured the fraction of each marker signal's remaining variance explained by a linear fit to the three cloud coordinates and averaged the fractions. Higher values indicate stronger linear association within the same cells.

[Marker association](figures/marker-association.png) increased in all 18 paired comparisons both before and after local smoothing. The median explained fraction rose from 8.3% to 20.8% before local smoothing and from 7.1% to 12.4% after. This in-sample measure concerns the cloud as a whole. It cannot establish the identity of the longest loop. With 93 genes, 1,100 cells and local PCA alone, the representative paths had 26.8%, 26.2% and 28.4% of vertices from regeneration days 1–3, close to the balanced sample's 27.3%. A representative path is not unique.

## Why the same stage-order score keeps appearing

[Draw-by-draw ordering](figures/order-audit.png) · [Angles by library](figures/library-gaps.png) · [Cell coordinates against collection day](figures/days-49001-1100.png)

We independently recalculated order by sorting stage means from the exported cell coordinates. The 72 arrays are distinct. Among the 27 smoothed 29-gene fits (three recipes, sizes and draws), 22 yield the exact same sequence. Starting at intact, the order is **intact → R28 → C7 → C1 → C14 → C28 → R1 → R2 → R3 → R7 → R14**, where C denotes a castration day and R a regeneration day. R28 is just beyond intact at the circular join and C7 comes before C1. Each of these disjoint adjacent swaps affects nine triples. That leaves 147 of 165 correct, or 89.1%. The other five scores are 140/165 three times, 131/165 once and 156/165 once. Angle spacing and within-stage spread can change considerably without changing the count.

A follow-up check of the two swaps used a single direction per fit for both libraries. The median shortest signed change from C1 to C7 was −18.4° pooled, −55.1° in library 1 and +30.1° in library 2. The sign differed between libraries in every one of those 27 fits. These are overlapping analyses of the same samples. A library suffix identifies a sample within a stage and does not establish longitudinal pairing. The split warrants caution about interpreting this as a precise chronology.

### Context from the original benchmark

The table uses only the **same three 1,100-cell draws and 29 genes**. Original fits come from saved estimates with verified input and output hashes. Here the measure is the median stage-order score. The native version uses fitted angles. The rank version spaces cells evenly in order around the circle before computing stage means.

| Method | Native | Rank |
|---|---:|---:|
| Earlier cHunter | 69.7% | 53.3% |
| PCA angle | 83.6% | 83.6% |
| VeloCycle | 84.8% | 84.8% |
| Standard scPrisma | 78.2% | 78.2% |
| cHunter with local PCA | 89.1% | 89.1% |
| cHunter with global MAGIC | 89.1% | 84.8% |
| cHunter with both | 89.1% | 89.1% |

Preprocessing differs, and the smoothed methods are exploratory. Of 3,300 cell selections at this setting, one lacked phase support with local PCA, three with MAGIC and none with both. Earlier estimates covered all cells. The local PCA scores were 147, 156 and 131 correct triples against 147, 140 and 131 for VeloCycle. This is insufficient to claim general superiority. The full original comparison covers 20 draws. Its means are a different summary. The larger earlier panel on these draws has 94 genes including Inpp4b, and there are no matched prior 2,200- or 4,400-cell fits here. See [per-draw prior scores](prior_draws.csv) and [prior means and matched medians](prior_summary.csv).

## Design and checks

- Each draw begins with 50 cells per library from 22 libraries across 11 stages in the pooled 16,813-cell L1/L2/L3 cohort. We append cells without replacement within each draw to reach 100 and 200 per library. Sizes are nested. The three draws measure sampling sensitivity.
- Of 12,982 unambiguous, nonconstant genes detected in at least 1% of cells, 93 belong to the mapped Hallmark set. The historical highly variable genes (HVGs) include 29 of these. Each of 99 permutations shuffles gene identities within HVG status and joint bins for mean log expression and detection, calculated using 20 quantiles of each within HVG status. The same permutations apply to both panels, all draws, sizes and methods. Controls can overlap the pathway. The median overlaps were one gene for 29 and two for 93.
- For the MAGIC comparison a single graph uses the historical 2,359 HVGs and all 17,444 archived cells, including 631 extra unsorted baseline cells only for graph construction and diffusion. Their average weight in the eligible cohort was 0.25%. We used four neighbours, one diffusion step, 100 PCs, decay 1, exact solver and seed 240308. The operator applied to all eligible genes agreed exactly with the MAGIC API on the historical 29 genes. It approximates the archived output with a relative L2 discrepancy of 0.112% and a maximum absolute difference of 0.096. [Input versions and hashes](inputs.json) identify the exact archive used here.
- Each target and control was processed identically through the [diameter-normalized ring score](../../../pilot150/TABLES.md#ring-score-and-decisions). For each setting we compare the median over three target draws with 99 control medians. These control tails concern loop prominence only. They do not test stage order, prove a biological cycle or estimate the rate of false positives on open trajectories. With 18 smoothed settings the minimum possible nominal p-value of 0.01 exceeds the first Holm threshold of 0.05/18.
- For targets we used the longest-lived Vietoris–Rips H₁ class over the field of three elements. We fitted the weighted cHunter coordinate at its lifetime midpoint with `k=3` and `alpha=0.2`. Only cells on the connected component carrying the loop have interpretable phases. Each of the 72 paths paired nontrivially with the cocycle and wound once. A winding check verifies consistency of the reconstruction and cannot identify a biological process.
- Stage labels balance sampling and score the output. Alignment uses one orientation for the whole fit and gives tied triples half credit. Strength is the magnitude of the mean unit vector, between 0 for cancellation and 1 for identical angles. Return is the angular distance from intact to C28 minus the distance from intact to R28. The shortest arc containing 90% of supported cells measures angular coverage in degrees. Medians are taken separately for each statistic.

## Plots and reusable outputs

Each cloud figure includes projected three-dimensional point clouds and persistence diagrams before and after smoothing. Marker colours represent S minus G2/M mean expression, saturated at ±0.25. Day plots place intact at zero turns and show the connected cells. Faded copies outside the unit interval illustrate the join.

| Cells | Draw 49001 | Draw 49002 | Draw 49003 |
|---:|---|---|---|
| 1,100 | [Clouds and H₁](figures/clouds-49001-1100.png) · [Days](figures/days-49001-1100.png) · [Markers](figures/markers-49001-1100.png) | [Clouds and H₁](figures/clouds-49002-1100.png) · [Days](figures/days-49002-1100.png) · [Markers](figures/markers-49002-1100.png) | [Clouds and H₁](figures/clouds-49003-1100.png) · [Days](figures/days-49003-1100.png) · [Markers](figures/markers-49003-1100.png) |
| 2,200 | [Clouds and H₁](figures/clouds-49001-2200.png) · [Days](figures/days-49001-2200.png) · [Markers](figures/markers-49001-2200.png) | [Clouds and H₁](figures/clouds-49002-2200.png) · [Days](figures/days-49002-2200.png) · [Markers](figures/markers-49002-2200.png) | [Clouds and H₁](figures/clouds-49003-2200.png) · [Days](figures/days-49003-2200.png) · [Markers](figures/markers-49003-2200.png) |
| 4,400 | [Clouds and H₁](figures/clouds-49001-4400.png) · [Days](figures/days-49001-4400.png) · [Markers](figures/markers-49001-4400.png) | [Clouds and H₁](figures/clouds-49002-4400.png) · [Days](figures/days-49002-4400.png) · [Markers](figures/markers-49002-4400.png) | [Clouds and H₁](figures/clouds-49003-4400.png) · [Days](figures/days-49003-4400.png) · [Markers](figures/markers-49003-4400.png) |

- [Summary](summary.csv), [observed fits](observed.csv), [all scores](scores.csv.gz), [three-draw medians](medians.csv) and [matching diagnostics](matching.csv). Control 0 is the observed panel. Codes `log`, `local`, `magic` and `both` follow the figure columns from left to right.
- [Design](design.npz) preserves the full eligible gene list, strata, panel indices, sample rows and marker values. Rows are offsets in the pooled annotation order. [Cell coordinates](cells.csv.gz) include stage, library, subtype, marker values, phase in turns, support and membership on the representative path. [Stage means](stages.csv) use 0 for pooled and 1 or 2 for the library suffix. [Order audit](order_audit.csv) and [signed gaps](angle_gaps.csv) allow direct review of the repeated scores.
- [Observed geometry](geometry.npz) stores clouds, diagrams, diameters, cocycles, weighted solutions, phases, support masks and path indices. Keys start with `p{genes}_{draw}_{cells}_{pipeline}_`. All 7,200 diagrams are in [six files](diagrams/) using the same key prefix followed by the three-digit control number. They contain 6,464,665 birth–death pairs. Control phases were outside the design.

## Reproduce

Use the [pilot environment](../../../pilot150/README.md), the public GSE146811 counts and annotations in the [benchmark setup](../../../README.md), and the MAGIC versions recorded in [inputs.json](inputs.json). The exact historical reconstruction also requires the three archived input matrices named below. Those files are external to this branch. The checked-in data suffice to verify the scores and redraw the figures without them. For the complete run, set `KARTHAUS` to the archive directory before running these commands.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.androgen prepare
python -m benchmarks.enrichment.androgen_stages "$KARTHAUS/h5ad/lum_raw.h5ad" "$KARTHAUS/h5ad/lum.h5ad"
python -m benchmarks.enrichment.androgen_input "$KARTHAUS/karthaus.h5ad" "$KARTHAUS/h5ad/lum_raw.h5ad"
python -m benchmarks.enrichment.androgen_grid --workers 5
python -m benchmarks.enrichment.androgen_phase
python -m benchmarks.enrichment.androgen_readout
python -m benchmarks.enrichment.androgen_summary
```

The optional command `python -m benchmarks.enrichment.androgen_context` verifies the prior benchmark estimates and requires those saved campaign files. To use only the exported pilot results, run the following from the project root.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.androgen_views
python -m benchmarks.enrichment.androgen_comparison
python -m benchmarks.enrichment.androgen_order
python -m benchmarks.enrichment.androgen_library
python -m pytest -q benchmarks/enrichment/test_androgen_stages.py
```
