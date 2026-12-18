# Androgen Response in three matched cell samples

See the [all-stage comparison of log expression, global MAGIC and local PCA](all-stages/README.md). The archived expression layer uses two successive normalization and log steps. It gives a different result on the same cells.

**With the count residuals tested here, local PCA smoothing increased the ring score, but comparable gene sets improved just as much.** This exploratory check covers one known pathway. It does not change the original enrichment analysis or provide a 50-pathway screen.

## Measured scores

The [ring score](../../pilot150/TABLES.md#ring-score-and-decisions) rewards one prominent persistent loop relative to competing loops and the cloud diameter. Higher scores indicate a more prominent loop. Every row uses the same 93 genes. Samples 49001–49003 each contain 50 cells per library for 22 libraries. They overlap by 88–97 cells per pair. Report the median across samples as one statistic for each pathway.

| Preprocessing and cells | Sample 1 | Sample 2 | Sample 3 | Median | Median for random panels | Nominal p |
|---|---:|---:|---:|---:|---:|---:|
| Whole-transcriptome depth, pooled, before smoothing | 0.0014 | 0.0099 | 0.0072 | 0.0072 | 0.0057 | 0.366 |
| Whole-transcriptome depth, pooled, smoothed | 0.0173 | 0.0137 | 0.0157 | 0.0157 | 0.0151 | 0.470 |
| Whole-transcriptome depth, L1 only, smoothed | 0.0230 | 0.0078 | 0.0119 | 0.0119 | — | — |
| Synthetic count adjustment, pooled, smoothed | 0.1394 | 0.0246 | 0.0664 | 0.0664 | 0.0452 | 0.263 |

The [proposed procedure](../README.md) estimated relative depth from all UMI counts and fitted gene rates and dispersions once across 16,813 pooled cells. Each pathway has its own three PCs and six local PCA passes with 110 neighbours. There was no MAGIC, extra cell selection or jitter. All 6,000 pooled before/after diagrams were obtained without coincident-point exceptions. The paired L1 sensitivity replaces the L2 and L3 cells in their original library slots while keeping the pooled count model fixed. Dashes indicate that we did not run a second matched background in L1.

For this quick check, we sampled 999 gene sets instead of the full proposal's 9,999. The eligible background has 12,982 genes. We binned each gene by raw mean UMI and detection fraction using 20 quantile bins for each variable. Each set matches the 93 target genes' counts in the 45 occupied joint bins. We drew without replacement inside each set, allowing overlap with the targets. The median overlap was three genes. Mean detection was 43.05% for the targets and 42.93% for the median random panel. Mean UMI was 2.735 and 2.810 respectively.

Each random list was held fixed across the same three cell samples. The upper-tail p-value is one plus the number of random medians at least as high as the observed median, divided by 1,000. The counts were 365 before smoothing and 469 after smoothing. In a descriptive paired check, 843 of 999 random sets improved and 497 gained at least as much as the target. These probabilities are conditional on the matching strategy. They do not correct for prior knowledge of the pathway or exploration of preprocessing.

## Applying the synthetic recipe

The [additional comparison](../bridge.py) used the same cells and matched gene lists. It estimated depth from the geometric mean of one plus counts within each panel, refitted gene rates and dispersion within every sample and used the pilot's scalar coordinate rescaling. The neighbourhood stayed at 10% of the cells. The steps change together, so any difference cannot be attributed solely to the depth estimator. Of the 999 matched gene sets, 262 scored at least as high.

We also independently shuffled the cells within each androgen gene 99 times in each sample and repeated the synthetic procedure. The three individual upper-tail probabilities were 0.01, 0.44 and 0.08. This comparison disrupts coexpression and shared depth patterns. It asks whether the score exceeds independently shuffled counts. The matched-gene analysis instead asks whether it exceeds scores from other genes measured in these same cells.

## Where is the loop?

[Sample 1](view-49001.png) · [Sample 2](view-49002.png) · [Sample 3](view-49003.png)

![Sample 1 in the same 3D view before and after smoothing, with a marked representative of the longest interval and both persistence diagrams](view-49001.png)

Both panels show all 1,100 cells. The lower diagrams plot loop birth and death distances. A longer vertical distance above the diagonal means longer persistence. The red line in each upper panel shows one representative path. It joins the endpoints of the unique birth edge through a shortest path on strictly earlier edges, then closes over that edge. We verified nonzero pairing with Ripser's longest-lived cocycle modulo three. This representative need not be unique and does not assign all cells to the loop. Stage labels enter only after computing the geometry.

For the pooled whole-transcriptome adjustment, 23/30, 22/29 and 26/57 cells along the smoothed paths were from regeneration days 1–3. The corresponding L1 counts were 15/16, 11/17 and 11/34. The first two paths concentrate on early regeneration. The third spans more stages. A local feature does not establish a complete trajectory through castration and return to intact.

## Reuse

- [Matched scores](matched.csv) use panel 0 for Androgen Response and 1–999 for random panels. `increase` is the difference between smoothed and unsmoothed medians.
- [Synthetic adjustment scores](panel_depth.csv) use the same indexing. Negative panel IDs mark independent within-gene shuffles in each sample.
- [Geometry](geometry.npz) preserves the pooled, paired L1 and panel-adjusted results under `pooled`, `l1` and `panel` prefixes. Each prefix has `scores` in sample by before/after order, plus `cloud`, `h` (birth and death), `diameter` and `path` (zero-based rows) indexed by draw and before/after. Stage, library and pooled subtype arrays follow the same sample order. Stages are intact, castration days 1, 7, 14 and 28, then regeneration days 1, 2, 3, 7, 14 and 28. `panels` indexes `genes`, `mean`, `freq` (detection fraction) and `bins`. The raw count matrices and all background diagrams remain in the local benchmark working directory.

Use the [pilot environment](../../pilot150/README.md) and the GEO files described in the [proposal](../README.md). Run from the repository root.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.androgen all
python -m benchmarks.enrichment.trace
python -m benchmarks.enrichment.paired
python -m benchmarks.enrichment.bridge
python -m benchmarks.enrichment.export
```

## When does a broader MAGIC graph help?

We used the 19 remaining existing 3,000-cell draws (19002–19020) after inspecting the development example 19001. These are exploratory comparisons on previously used data. Every positive condition scores the original 150 cyclic target genes. [MAGIC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6771278/) used 10 neighbours, three diffusion steps and 20 PCs for graph construction. Extra genes affected the graph and its normalization. The expression values diffused and projected to PC1–3 were always the same normalized targets within each comparison. All fits use the cHunter weighted phase from the longest-lived class.

Mean phase agreement compares estimated angles to true phase, allowing a global rotation and reversal. Order agreement compares circular ranks instead, ignoring most spacing errors. Both range from zero to one, with one perfect. We include every draw regardless of ring score.

| Input to the graph or smoother | Phase agreement | Order agreement |
|---|---:|---:|
| MAGIC on 150 targets | 0.076 | 0.403 |
| MAGIC with 150 extra genes from the same cycle | 0.755 | 0.813 |
| MAGIC with 150 extra genes from an independent open gradient | 0.091 | 0.427 |
| Local PCA after the synthetic count adjustment, targets alone | 0.903 | 0.908 |

The same-cycle graph beat the gradient graph on phase agreement in all 19 draws. The comparison with local PCA changes normalization too. It measures full pipelines. This is a controlled test of extra graph information. It does not reproduce a full transcriptome or test enrichment probabilities.

As a negative control, we shuffled each target gene and measured agreement with the original cycle. The means were 0.020 with 150 intact cyclic genes added to the graph and 0.018 with those extras shuffled too. This gives little indication of transferred phase here. It does not rule out [correlations induced by imputation](https://pmc.ncbi.nlm.nih.gov/articles/PMC6415334/) in other settings.

**Implication for the paper.** A pathway can be enriched for a loop conditional on a shared cell graph. To test that claim, apply a single fixed graph to all observed and matched background sets. A separate fit without shared geometry checks whether the target genes alone carry the loop. A global and a pathway-only result support different levels of evidence.

[Per-draw scores](magic_context.csv) use the [pilot definitions](../../pilot150/TABLES.md). [Angles](magic_angles.npz) contain the original simulated phase under `true_{seed}`, fitted angles in radians under `phase_{seed}_{case}` and local input checksums under `source_{seed}_{case}`. The case codes are `target`, `same_cycle`, `plus_arc`, `local`, `scrambled_plus_cycle` and `scrambled_all`. With the original synthetic matrices from `python -m benchmarks.simulate`, run `python -m benchmarks.enrichment.magic_context`.
