# Reusing the two-window Hallmark screen

[Results](README.md) · [Pilot](PILOT_RESULTS.md) · [Screen plan](SCREEN_PLAN.md) · [Checks added after ranking](DIAGNOSTICS.md)

## Populations, genes and draws

[Preparation](prepare.py) uses [GSE146811](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE146811) count and annotation files. The primary population contains 16,813 L1/L2/L3 luminal cells from two libraries at each of eleven stages. Ordered stage codes 0–10 mean intact, castration days 1/7/14/28, then regeneration days 1/2/3/7/14/28. The early window is the 6,065 cells from stages 4–8, including the last castration baseline.

The original cohort adds 631 cells from the T00 unsorted library. The 19,287 features detected in at least three of the original 17,444 cells form a common feature universe. This is the only cohort-wide feature prefilter for the HVG screen. Normalization uses UMI totals across **all 27,998 raw columns**, including those outside the universe. The selection masks for highly variable genes (HVGs) are computed separately on all cells in each window before any draws. The implementation uses Scanpy 1.11.1, Seurat flavour, default thresholds. It selects 1,637 HVGs over the series and 1,838 early on the single log. On the archived second log it selects 2,364 and 2,496.

Each of the 50 Hallmark 2020 pathways uses distinct mapped mouse symbols. The primary and paired analyses discard symbols ambiguous in the original raw names. The manuscript replay uses the original names and membership. [Coverage](coverage.csv) records the number of retained genes, with counts restricted to the universe under `unique_measured`. [Gene lists](diagnostics/genes.csv.gz) identify every input panel. The primary all-stage and early panels share 21 androgen and 38 E2F genes respectively.

The 10 paired seeds are 49001–49010. Sample 50 cells per library from the entire series. In early regeneration keep the same 500 selected cells and add 60 per early library without replacement, giving 110 per library. Both windows therefore use 1,100 cells per draw. Cell order and membership are identical across pathways and paired settings. Overlap between windows and draws makes the results measures of sampling sensitivity. In the two full early runs all 6,065 early cells enter once at their observed library proportions.

## Expression

- **Single log.** For count x and full raw cell depth N use L = ln(1 + 10,000 x / N). This is calculated from the public counts. The archive layer named `raw_counts` is already logged in base 2. The code checks every nonzero entry against L / ln 2.
- **Renormalize.** Set Z = 10,000 L / sum(L) per cell, summing across the 19,287 retained features. This is a cell-specific rescaling of already logged expression.
- **Second log.** Use ln(1 + Z). For the local paired analyses use the stored pre-MAGIC `log1p_10k` layer after checking the formula. The maximum absolute discrepancy was below 0.000001. The historical refit uses the March layer itself. That layer and the corresponding 2,359 columns in the other archive differ at 102 entries by at most 0.000000239.

| Code | Change relative to primary |
|---|---|
| primary | Single log, window HVGs, three PCs, local smoothing, keep all sampled cells |
| pc2, pc5 | Fit up to two or five PCs |
| post02 | Remove up to the sparsest 2% after smoothing |
| renorm | Use Z, keep primary HVGs |
| second | Use the archived second log, keep primary HVGs |
| second_hvg | Use the archived second log, reselect HVGs on that layer |
| cross | Use the other window's single-log HVGs |
| detected | Use nonconstant genes detected in at least 1% of cells in the window |
| full, full_second | Use every early cell once under primary or second_hvg settings |
| unsmoothed | Additional check using the three primary PCs before smoothing |

No global MAGIC graph enters these comparisons. The [historical replay](#historical-replay) is separate.

## Geometry and scores

1. Fit centred, unscaled PCA per pathway and sample using full SVD. Use leading axes up to numerical rank. In the five-PC sensitivity, Pancreas Beta Cells used three axes across all stages and four early. All 20 such rows explicitly carry `reduced_rank`. No local fit had rank below two.
2. For every point, find the nearest floor(n/10) other points, with n the initial sample size. The count is 110 on the balanced samples, 606 on the full early data and 60 in simulations. Use Gaussian weights with width equal to the farthest neighbour distance. Compute a local weighted mean and the leading direction of the weighted covariance. Take half the displacement towards the mean after projecting the displacement perpendicular to that leading direction. Recompute neighbourhoods and directions for six simultaneous updates. Collapsed neighbourhoods have zero displacement. The initial PC basis is fixed.
3. If filtering, measure distance to the 15th other point at the specified step. Keep ties at the boundary, with at most floor(n × fraction) removals. There is no distance-to-centre cutoff, jitter or iterative rejection. The [pilot](PILOT_PLAN.md) compared both trimming times.
4. Use the complete Euclidean Vietoris–Rips H₁ diagram over the field of three elements. For a loop, birth is the distance threshold at which it appears and death the threshold at which it fills in. Order lifetimes (death minus birth) as L₁ ≥ L₂ ≥ … . Compute the contrast C = L₁ − L₂/2 − L₃/4 − L₄/8 − … . Let D be the maximum pairwise Euclidean distance. The primary ring score is C / (D × √3/2). An empty diagram scores zero. Distances used for filtration are float32. Diameter and lifetime calculations use float64. The archived `median_ring` substitutes √2 times the median pairwise distance for D and is a diagnostic only.
5. For each window and setting, rank decreasing median score over ten complete draws. Equal scores share their average rank. `q25` and `q75` are score quartiles. `best`, `worst` and `top_five` summarize ranks computed separately inside each draw. The full early sets have one observation each. Their repeated quartile values carry no uncertainty information.

[Overview](screen/overview.csv) includes rank correlations. Spearman correlation is the Pearson correlation of ranks. `size_rho` compares gene count and median score, `primary_rho` compares median scores with the primary fit, and `pairwise_rho` is the median correlation across distinct pairs of sample rankings. `top5_overlap` counts sets in both the given and the primary top five.

## Circular coordinates

For the specified biological panels, take the unique longest-lived class and fit the weighted cHunter coordinate at the interval midpoint using weight parameter k = 3 and alpha = 0.2. The weight parameter stays fixed when the number of PCs changes. A representative loop must pair nontrivially with the cocycle and have absolute winding one in the fitted coordinate. Use only cells in its connected component at the midpoint. Support is the number of those cells, coverage divides by the initial draw size, and `arc90_deg` is the shortest arc containing at least 90% of supported cells. `trace_n` counts vertices on the representative, `trace_stages` counts represented stages, `trace_early` is its fraction of cells in stages 4–8, and `active` counts classes alive at the midpoint. A failure leaves the phase metrics blank and retains the independently computed ring score.

**Stage order.** Compute the circular mean within each treatment stage. Over all 165 triples of distinct stages, count the fraction in circular chronological order with a single global reversal permitted and ties receiving half credit. The pooled score lies between 0.5 and 1. The two library series use the same pooled orientation. `native` uses the fitted angles and `rank` uses angular ranks before averaging. This latter measure is unrelated to pathway rank. Minimum strength is the smallest magnitude of any stage mean unit vector. The C28 and R28 distances are the shorter angular distances from intact. The return measure subtracts the R28 distance from the C28 distance.

**Markers.** Use mean single-log expression of disjoint S and G2/M markers from the Regev list, scored in the same cells. Fit sine and cosine of phase to each marker average with a separate intercept for each library. R² is one minus the residual sum of squares divided by the residual sum of squares from library intercepts alone. The estimates are in-sample across cells. The plotted expression subtracts the fitted library intercept. Peak separation is the shorter absolute angle between the two fitted harmonic maxima. It is invariant to reversing or rotating the coordinate. Sparse parts of a fitted curve involve extrapolation.

The primary marker check in [main.csv](screen/biology/main.csv) excludes all genes used by primary early panels (18 S and 28 G2/M markers remain). The [paired analysis](screen/biology/paired-markers.csv) also excludes genes used under the early second-log HVG rule (18 and 27 remain). This accounts for the small difference between the two sets of marker R² values. The averaged R² is the arithmetic mean of the two individual values in each draw. Marker expression is internal evidence, without ground-truth phase labels.

## Historical replay

[Historical code](historical.py) uses the archived March MAGIC output as a reference. Refit MAGIC with knn = 4, decay = 1, t = 1, n_pca = 100, exact solver, seed 240308 and four jobs. The March two-step layer and the single log with old genes have 2,359 features. The single log with reselected features has 1,595. The one-step matrix product was checked against the package transform for androgen genes.

Fit 50 PCs using ARPACK with seed 0 and retain the first five in float32. For 20 passes compute Gaussian density on 30 neighbours including self with width 0.3. Keep cells strictly between the 0.4th and 90th percentiles at each pass. This leaves 1,933 cells. For each pathway fit two ARPACK PCs with seed 0, cast to float32, estimate Gaussian kernel density with bandwidth 0.2 and keep values strictly above the 5th and below the 100th percentile. Compute full Ripser H₁ over the field of two elements. For descending lifetimes the paper's exponent-99 score uses contrast L₁ − 98 × (L₂/99 + L₃/99² + … + L₆/99⁵), treating missing terms as zero, with the same diameter normalization. The [crossed control](crossed.py) fixes both cell index lists from the other run and refits pathway PCs on the fixed global cells. MAGIC is still fitted separately for each transform.

## Files and commands

See the [reanalysis guide](REPLAY.md) for array keys, scripts and run order.
