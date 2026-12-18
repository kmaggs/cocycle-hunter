# Does the smoothed early-regeneration loop stand out?

**The 48- and 71-gene cell-cycle panels each exceeded all 99 matched sets.** Five of the 99 matched 251-gene panels scored at least as high as the corresponding cell-cycle panel. This exploratory comparison uses all 6,065 early-window luminal cells. We selected the HVGs and calculated every score in that window.

| Genes | Smoothed score | Median matched score | Matched scores ≥ observed | Monte Carlo p | Holm-adjusted p |
|---:|---:|---:|---:|---:|---:|
| 48 | 0.291 | 0.022 | 0/99 | 0.01 | 0.03 |
| 71 | 0.237 | 0.023 | 0/99 | 0.01 | 0.03 |
| 251 | 0.108 | 0.037 | 5/99 | 0.06 | 0.06 |

![Smoothed scores and all matched gene controls](comparison.png)

For the one-sided test, add one to the number of matched scores at least as high as the observed score and divide by 100. The smallest possible unadjusted p-value is 0.01. Holm adjustment covers these three smoothed panels. They share genes, cells and prior exploration of the time window and preprocessing. The results support unusual loop prominence relative to comparable genes here. They cannot establish correct biological phase or independent replication. For the 251-gene comparison, observed mean log expression was slightly below every matched set despite exact matching by bins. The estimate of 0.06 is too close to the threshold to draw a sharp distinction with this many permutations.

**Does smoothing increase the score of other gene sets too?** Yes. The median paired changes in the matched controls were +0.017, +0.016 and +0.032 for the three sizes, respectively. The corresponding changes for the cell-cycle genes were +0.280, +0.218 and +0.093. For the first two sizes, zero of 99 controls gained as much as the cell-cycle genes. For 251 genes, five gained as much. These comparisons of changes are descriptive. Before smoothing, 17, 6 and 7 of the respective 99 control scores equalled or exceeded the observations.

## How to read the figures

A larger ring score means that one loop stands out more strongly relative to competing loops and the diameter of the cloud. Each dot in the score plot is one matched set. Only the horizontal position gives its value. The diamond shows the observed score. The count at right includes ties.

The point clouds below use the same 6,065 early-window cells throughout. The first column shows the cell-cycle panel. The other columns show the matched sets ranked 50th and 99th in ascending order of smoothed ring score. The colours indicate treatment day. Each set has its own three principal components. Different orientations can reflect the choice of axes.

![Observed and matched point clouds](examples.png)

The [test design](DESIGN.md) defines the statistical comparison, matching diagnostics and limits of interpretation. [Planning for all stages](ALL_STAGES_PLAN.md) uses previously saved results. This test did not refit any all-stage data.

## Outputs and checks

- [Summary](summary.csv) and [individual scores](scores.csv). Draw zero is the observed set. Scores labelled `before` and `after` refer to the six local PCA updates. Gain means after minus before. The `null_ge` columns count matched values at least as large as the observed value. The raw and Holm-adjusted probabilities concern the smoothed score only.
- [Gene lists](draws.npz). Arrays named Small, Medium and Large contain indices into `genes` for every draw. Mean log expression, detection fraction and joint bin are stored as `mean`, `detection` and `strata`. Overlap counts genes shared with the corresponding observed set.
- [All 600 persistence diagrams](intervals.npz). Each key combines panel, three-digit draw and state, for example `Small_001_after`. The two columns are birth and death distances in PC1–3. Lifetime is death minus birth. The score table gives the leading interval's endpoints, longest and second-longest lifetimes, number of positive-lifetime intervals and diameter (maximum pairwise distance).
- [Example coordinates](examples.npz) contain the median and maximum controls before and after. The `_draw` field gives their draw number. The `_trace` arrays index one path around each leading smoothed loop. These paths have a nonzero pairing with the corresponding cocycle. Full per-draw coordinates, diagrams and scores are retained locally under `benchmarks/.run/androgen_check/early_hvg/matched/`. The [observed coordinates](../geometry.npz) come from the original early-window analysis.

The experiment uses the [same environment and raw archive](../README.md) as the observed analysis. To regenerate figures and run the checks from the committed files, only the last two commands are needed.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.early_null --prepare "$LUM_RAW"
python -m benchmarks.enrichment.early_null --workers 4
python -m benchmarks.enrichment.early_null_summary
python -m benchmarks.enrichment.early_null_plot
python -m pytest -q benchmarks/enrichment/test_early_null.py
```
