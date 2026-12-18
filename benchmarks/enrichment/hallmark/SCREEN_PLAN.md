# Two window Hallmark screen

This plan was saved after the [dimension and density pilot](pilot/choice.json) and transfer check, before computing these 50-way rankings. This is a descriptive screen. The biology and earlier targets are known. The two windows overlap. A high rank is not a probability of enrichment or evidence of repeated cycling in individual cells.

## Primary analysis

- Use all 50 Hallmark 2020 pathways in both windows, pooled L1/L2/L3, one unambiguous mouse symbol per feature. Use the original counts from GSE146811. Compute natural log of 1 + 10,000 × counts / total cell UMIs over all 27,998 features. Keep the same 19,287 features detected in at least three cells of the 17,444-cell historical cohort for the variability calculation. No MAGIC. No removal of specific stages.
- Choose highly variable genes (HVGs) with Scanpy 1.11.1 Seurat defaults across each **whole** time window before subsampling. All 16,813 time-course cells give 1,637 HVGs. The 6,065 cells from castration day 28 and regeneration days 1/2/3/7 give 1,838. Intersect each Hallmark with the applicable list once. The [retained sizes](coverage.csv) are known before scoring.
- Ten 1,100-cell samples per window, seeds 49001–49010. Give every library 50 slots over all 11 stages, or 110 slots across the five early stages. Within each early library retain the original 50 and draw an additional 60 without replacement. Reuse the same ordered cell indices across all pathways and paired comparisons. The [design](design.npz) and [source checks](inputs.json) are frozen.
- For each pathway in each sample fit three centred unscaled PCs, six local line smoothing passes with 110 neighbours, no trimming, and the diameter-normalized dyadic ring score from the [pilot plan](PILOT_PLAN.md). Use up to the available numerical rank. Record actual dimensions and distinguish failed or rank-below-two fits (unranked) from empty diagrams (zero). Report all 50 sets.
- Rank by decreasing median ring score across all ten samples. Equal scores share the average rank. Report 25th–75th score percentiles, individual sample ranks, best and worst rank and number of sample ranks at most five. The shared libraries and repeated cells make these sensitivity summaries, not independent replicates or confidence intervals. No hypothesis tests, matched random genes or adjustment of ranks by gene count. Inspect the relation of size to score.
- Check Androgen Response, G2-M Checkpoint, E2F Targets and Mitotic Spindle. For interpretation, examine supported circular coordinates, treatment order for Androgen Response in the full series, and S and G2/M markers for cell-cycle sets in the early window. Exclude every gene used in a primary pathway fit in that window from those marker lists. Account for library when looking at marker variation. No stage or marker information enters the score. Use the first draw for point clouds, regardless of rank.

## Sensitivity analyses

Keep other choices fixed unless indicated. Report all results even if the primary ranking is weak.

1. Two PCs, five PCs, and separately three PCs with up to 2% sparsity filtering after smoothing. The latter improved the known 93-gene androgen example but worsened open and filled controls.
2. Keep primary memberships while rescaling each single-log row to sum to 10,000 over the 19,287 genes, with and without taking log1p again. Also use the archived second log with HVGs re-estimated on that layer in the relevant window.
3. Apply each window's single-log HVG list in the other window. Separately use nonconstant genes detected in at least 1% of the relevant window, which retains the wider 93-gene androgen panel.
4. Score all 6,065 early cells together, 606 neighbours, using the primary single-log recipe and separately the archived second log with its own early HVGs. These are single unbalanced fits.
5. Revisit the historical cohort and paper pipeline separately. Reproduce the printed scores on the archived March matrix. Refit global MAGIC on the archived two-step inputs, on the genuine single log with the same old features and on the single log with re-estimated features. Use the original global and panel density filters, two PCs, field of two elements and exponent 99. Keep this score scale and cohort separate from the local screen. No reuse of the original probabilities.

All alternatives are descriptive. No downstream replacement of the primary choice based on the ranks.

