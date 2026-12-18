# Median pair distance in the androgen ring score

Replacing the diameter improved the 93-gene single-log panel's rank at all three sample sizes and worsened the archived two-step panel's rank at all three. No new nominal p-value fell below 0.05.

All 11 stages are present, including castration and regeneration day 14. We reused the existing [single-log](../single-log/README.md) and [archived two-step](../all-stages/README.md) local PCA fits without MAGIC. This post hoc comparison changes only the denominator. The cells, smoothing, persistence diagrams, leading loop and circular coordinates stay fixed.

For each fitted cloud, replace the maximum pairwise Euclidean distance D in the [ring score](../../../pilot150/TABLES.md#ring-score-and-decisions) by √2 times the median of all distances between distinct cells. Each unordered pair counts once. This factor reproduces the population diameter for uniformly sampled points on a circle and cancels in the rankings. Apply the change separately to each draw of each panel, then take its median score over the three draws.

| Expression | Cells | Target score, original → new | Median control score, original → new | Controls ≥ target, original → new | Nominal p, original → new |
|---|---:|---:|---:|---:|---:|
| Single log | 1,100 | 0.102 → 0.228 | 0.096 → 0.155 | 45 → 16 | 0.46 → 0.17 |
| Single log | 2,200 | 0.072 → 0.178 | 0.076 → 0.120 | 50 → 20 | 0.51 → 0.21 |
| Single log | 4,400 | 0.062 → 0.138 | 0.067 → 0.114 | 54 → 38 | 0.55 → 0.39 |
| Two-step | 1,100 | 0.310 → 0.346 | 0.113 → 0.169 | 3 → 11 | 0.04 → 0.12 |
| Two-step | 2,200 | 0.284 → 0.312 | 0.105 → 0.163 | 5 → 16 | 0.06 → 0.17 |
| Two-step | 4,400 | 0.209 → 0.233 | 0.103 → 0.152 | 13 → 26 | 0.14 → 0.27 |

Controls ≥ target counts how many of the 99 previously matched panels had a three-draw median at least as high as the target's. The nominal one-sided p-value is (1 + count) / 100. The control lists were fixed using the archived expression layer and retained across conditions. These are descriptive tails with no adjustment for the preprocessing, score or sample-size comparisons.

## Reproduce

The [1,800 fit records](scores.csv.gz) include the original diameter, exact median pair distance and both scores. Control 0 is the observed panel. [Panel medians](medians.csv) and [summary](summary.csv) use `original` for diameter and `robust` for the median-based alternative. All original scores and diameters agree exactly with the earlier exports.

From the repository root in the [pilot environment](../../../pilot150/README.md), regenerate the tables from the exported distances and verify the original scores with

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.androgen_median --summary-only
```

To recalculate distances from the 1,800 cached point clouds, omit the flag after running the two earlier pilots. The [implementation](../../androgen_median.py) reads only the local PCA fits for these 93-gene panels.
