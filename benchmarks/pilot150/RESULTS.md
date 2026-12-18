# When is a cycle detectable?

[Ring detection report](../output/pdf/ring-detection.pdf) · [3,000-cell phase report](../output/pdf/preprocessing-150.pdf) · [Rotatable 3D examples](../output/preprocessing-150.html) · [LaTeX table](../figures/pilot150/tables/independent/ring-detection.tex) · [Definitions](TABLES.md) · [Reproduction](README.md)

**Count adjustment followed by local PCA made cHunter substantially more sensitive to simulated cycles.** A separate question is how accurately an inferred angle locates each cell on the cycle. A good angle can exist without a significant ring. Keep the two analyses separate.

## Suggested text for the manuscript

We tested whether a persistent loop could be detected before interpreting a circular coordinate. We fixed the preprocessing settings on earlier simulations, then generated 100 new draws of 600 cells per condition. Each programme contributed 150 spliced genes. For each dataset, we compared the diameter-normalized ring score to 99 null scores obtained by independently permuting cells within each gene and repeating the full preprocessing and persistence calculation. At a per-dataset threshold of p ≤ 0.05, the original pipeline detected 3 of 100 isolated cycles and 3 of 100 cycles accompanied by an independent gradient. After count adjustment and local PCA smoothing, the corresponding detection counts were 94 and 68. Between three and five of the 100 draws were called in each of three negative controls. Thus, preprocessing increased sensitivity in this simulator while retaining low empirical false calls on these controls. A significant result is evidence against independent gene shuffling. Other forms of structured dependence may also give rise to persistent loops.

### Ring detections in 100 new draws per condition

| Simulated geometry | Genes | Original cHunter | Adjusted + local PCA | 95% interval for adjusted rate |
|---|---:|---:|---:|---:|
| Shuffled expression | 150 | 9/100 | 4/100 | 1.6–9.8% |
| Open gradient | 150 | 6/100 | 5/100 | 2.2–11.2% |
| Gradient + shuffled genes | 300 | 4/100 | 3/100 | 1.0–8.5% |
| Genuine cycle | 150 | 3/100 | **94/100** | 87.5–97.2% |
| Cycle + gradient | 300 | 3/100 | **68/100** | 58.3–76.3% |

Each row uses the same 100 seeds. The first three rows have no cycle. The third preserves the gradient, gene count, row order and column order of the mixed panel, replacing only the 150 cyclic genes by their shuffled counterparts. A call requires at most four of the 99 shuffled scores to equal or exceed the observation. The intervals are Wilson intervals for a proportion across draws. No rows were pooled and no p-value was selected across preprocessing choices. [Rates](../figures/pilot150/tables/independent/rates.csv) · [Per-dataset decisions](../figures/pilot150/tables/independent/calls.csv) · [Paired differences](../figures/pilot150/tables/independent/differences.csv)

Both pipelines start with identical raw counts. The original uses three PCs of log-normalized counts. The adjusted method takes three PCs of gene-wise negative binomial residuals, then moves each point halfway toward a weighted mean of its 60 nearest neighbours, preserving its position along the leading local PC. Repeat six times, refitting neighbours and directions each time. The ring score compares the longest loop lifetime with the remaining lifetimes and rescales by the diameter. The [data dictionary](TABLES.md) gives the exact formula.

**What did local PCA add?** Count adjustment alone detected 9/100 isolated cycles and 3/100 mixtures. With ordinary averaging at the same neighbourhood and number of passes, these counts were 97 and 59. Relative to averaging, local PCA gained 9 percentage points on mixtures, with a paired 95% bootstrap interval from −1 to +19 points. The advantage of the particular smoothing rule for detection is uncertain. The 600-cell mixed phase estimate improved by 0.192 over averaging, with an interval from 0.146 to 0.239. These intervals resample the 100 paired draw differences 10,000 times. [Smoothing contrasts](../figures/pilot150/tables/local_vs_mean.csv) · [Phase contrasts](../figures/pilot150/tables/phase_pairs.csv)

### Why retain the original table?

All 80 original p-values were reproduced. Some of these draws informed the choice of smoother. This is the development comparison, separate from the 100 new draws.

| Original 600-cell panel | Original | Adjusted + local PCA |
|---|---:|---:|
| Shuffled expression | 1/20 | 1/20 |
| Open gradient | 1/20 | 0/20 |
| Genuine cycle | 2/20 | 18/20 |
| Cycle + gradient | 0/20 | 16/20 |

The [paired reanalysis](../figures/pilot150/tables/reanalysis.csv) includes the less aggressive smoothing and diffusion settings. The separate [3,000-cell permutation experiment](../figures/pilot150/tables/replication.csv) used adjusted diffusion. It detected 20/20 of each positive and called 0/20 shuffles and 2/20 open gradients. The [calibrated decisions](../figures/pilot150/tables/calibration_summary.csv) use a different threshold learned from separate simulated controls. They should not be combined with the permutation results.

## Accuracy of the circular coordinate

Phase agreement is the mean cosine of the difference between fitted and simulated angles after a global rotation and optional reversal. One means a perfect match. Each entry below averages all draws for a true cycle, including failed detections. The 600-cell and 3,000-cell evaluations use different draws.

| Estimator | 600 isolated | 600 mixed | 3,000 isolated | 3,000 mixed |
|---|---:|---:|---:|---:|
| Original cHunter | 0.103 | 0.078 | 0.030 | 0.027 |
| Adjusted PC1–2 angle | 0.897 | 0.560 | 0.908 | 0.553 |
| Adjusted PC angle, pair chosen by radius | 0.897 | 0.739 | 0.908 | 0.821 |
| cHunter after adjusted diffusion | 0.756 | 0.596 | 0.890 | 0.875 |
| cHunter after adjusted local PCA, 10% of cells and six passes | 0.860 | 0.741 | 0.900 | 0.897 |
| cHunter after adjusted local PCA, 5% of cells and three passes | — | — | 0.891 | 0.892 |

The lighter setting was primary for phase at 3,000 cells. The six-pass setting was primary for detection at 600 cells. Its 3,000-cell mixture fit was added after the other results were known. Dashes mark untested phase settings on this independent sample. [Full phase results](../figures/pilot150/tables/phase_summary.csv)

A simple projection is competitive. Among the three pairs of the first three adjusted PCs, choose the pair whose distance from the origin has the smallest standard deviation relative to its mean. Take the angle in that plane. This exploratory rule uses no true phase labels. Its 600-cell mixed agreement was 0.739 against 0.741 for cHunter with local smoothing. On the same smoothed points, the selected projection reached 0.757. These results do not support universal superiority in phase accuracy.

The methods did differ in how strongly their angles predicted the independent gradient. In the 600-cell mixtures, adding one sine and cosine of ranked phase to an intercept reduced five-fold prediction error for the gradient by 24.35% for the selected adjusted PC angle, 19.17% for the selected angle on the smoothed cloud and 9.22% for cHunter on that cloud. Smaller values mean less gradient prediction in this particular regression. [600-cell projection results](../figures/pilot150/tables/projection_600_summary.csv) · [3,000-cell projection results](../figures/pilot150/tables/projection_summary.csv)

## Reading the point clouds

In the [interactive comparison](../output/preprocessing-150.html), choose **Cycle + gradient**, then switch between simulated phase, fitted phase and the independent gradient. Drag either cloud to rotate both. Each point in the diagram represents a loop. Its vertical distance above the diagonal gives its lifetime. The orange diamond marks the longest-lived loop.

- [Draw 22001](../figures/pilot150/ring-22001.png) was the first independent draw. The adjusted method missed the mixture despite 0.859 agreement, and called the gradient with shuffled genes.
- [Draw 22002](../figures/pilot150/ring-22002.png) was the first with both positives detected and all three controls negative after local PCA. This occurred in 58 of 100 draws. It was selected to illustrate a success.
- [Draw 22039](../figures/pilot150/confirmation-mixed-typical.png) was closest to median mixed phase agreement and [draw 22091](../figures/pilot150/confirmation-mixed-weakest.png) had the lowest. The [selection table](../figures/pilot150/tables/illustrations_600.csv) includes the isolated cases.

![A successful draw with before-and-after point clouds and persistence diagrams](../figures/pilot150/ring-22002.png)

## Placement alongside the other methods

Keep the original head-to-head phase comparison and report the detection table as a separate cHunter analysis. [VeloCycle](https://www.nature.com/articles/s41592-024-02471-8) models phase on a circular manifold and can test velocity with appropriate data. [scPrisma](https://www.nature.com/articles/s41587-023-01663-5) uses a chosen template and includes a projection-proportion diagnostic. We found no directly equivalent calibrated ring decision in these published phase workflows. Producing an angle alone does not count as detecting a ring. This new within-gene shuffle test also differs from cHunter's existing random-gene-set test. This study supplies the gene panels and evaluates a single simulation family. It does not validate pathway discovery or biological transfer.
