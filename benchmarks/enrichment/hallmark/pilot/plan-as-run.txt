# Choose dimension and density filtering before ranking pathways

A small exploratory pilot. This plan predates the new scores. The earlier androgen and cell-cycle results motivated the choices. No new matched gene-set probabilities, rankings or pathway-specific tuning in this step.

## Paired fits

- Compare two, three and five leading centred, unscaled PCs. For each, keep all cells or remove up to 2% or 5% once, either before or after smoothing. Use the distance to the 15th other cell. Remove the largest distances, at most floor(n × fraction), retaining all ties at the boundary. Measure sparsity at the point of removal. Neither distance from the centre nor treatment labels enter selection.
- In each initial PC space, use six local PCA half-steps perpendicular to the leading local line, Gaussian weights and floor(n/10) neighbours from the original sample size throughout. Recompute neighbours after each step. No refitting of the original PC basis, additional rescaling, MAGIC, jitter or iterative trimming.
- Use the diameter-normalized dyadic [ring score](../../../pilot150/TABLES.md#ring-score-and-decisions), computed from the full Euclidean Vietoris–Rips H₁ diagram over the field with three elements. Save the retained indices, diagram, lifetime contrast (the numerator), diameter and number of intervals. A cloud without a loop scores zero. For diagnostics only, count points within half the median distance to the mean in the untrimmed, smoothed cloud. A central point need not be a contaminant.

## Decision data

Use 16 new 600-cell draws of the [original simulator](../../simulate.py), seeds 24001–24016. Reserve 24101–24108 for a separate check after selection. Each draw supplies an isolated cycle, open arc, gene shuffle (150 genes each), cycle plus an independent gradient and gradient plus shuffled genes (300 genes each). Use the ordinary single-log input intended for this screen, ln(1 + 10,000 × spliced counts / total simulated spliced counts in the input panel). Simulated panels lack the full expression background used for real-cell normalization. These results do not replace the independent negative-binomial simulation benchmark.

Add two geometric checks in five coordinates before PCA. A uniform filled disk has no hole. A narrow noisy ring with 3% of cells scattered inside radius 0.5 tests whether filtering can remove known interior points. Both have small out-of-plane Gaussian scatter. These check the geometry only.

- Separation for a comparison is the fraction of all positive–negative draw pairs where the positive ring score wins, with half credit for ties (area under the ROC curve, AUC). Use the minimum across isolated cycle vs shuffle, isolated cycle vs arc, and mixed vs gradient plus shuffle. A value of 0.5 is chance separation. No binary significance calls.
- Check phase recovery for both simulated positives with the weighted cHunter coordinate of the longest-lived class. Measure circular rank agreement after allowing a global reversal and rotation, multiplied by the fraction of all original cells on which phase is supported. The product penalizes deleting cells. A failed or undefined solution gets zero and is logged.
- Choose dimension first among untrimmed fits. Keep dimensions within 0.03 of the strongest minimum AUC. Of those, keep dimensions within 0.03 of the strongest worst-case median phase recovery over the two positives. Prefer the existing 3, then 2, then 5 in a near tie.
- In that dimension adopt trimming only if the minimum AUC improves by at least 0.03, neither median phase recovery falls by more than 0.03, and the 90th percentile of the ring score rises by no more than 0.02 for each negative including the disk. If several qualify, favour higher minimum AUC, then less trimming, then trimming after smoothing. These tolerances are practical pilot choices. The small check set will be reported without reselecting.
- Inspect all settings on the three previous balanced draws of the 93-gene Androgen Response panel (all stages) and the 48- and 71-gene early VeloCycle panels, now at 1,100 cells per draw and with single log. These familiar examples illustrate transfer. Neither their scores nor the desired Hallmark ranks choose the recipe.

## Next stage

Save the selected settings before the first full ranking. Use the same settings for all Hallmark 2020 sets and both windows. Keep untrimmed and alternative PC results visible. Retain all time points in the full series and the existing early window (castration day 28 and regeneration days 1, 2, 3 and 7). Rank by median score over ten balanced 1,100-cell draws per window. This is descriptive prioritization. No matched-control campaign, manuscript edits or androgen-panel expansion.
