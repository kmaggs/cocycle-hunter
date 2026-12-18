# Circular gene set enrichment in regenerating prostate

[Completed 50-pathway screen, PCA and density pilot, and historical replay](hallmark/README.md)

[Follow-up on Androgen Response and the synthetic MAGIC comparison](androgen-pilot/README.md)

**Earlier proposal for matched-gene testing.** The coverage counts below are measured. The subsequent [descriptive screen](hallmark/README.md) reports pathway rankings using a separate design. The matched-gene tests proposed below have not been run across all pathways.

The primary question is whether a predefined pathway produces a more prominent persistent loop than comparable gene sets in the same cells. A second question is whether cells follow the castration and regeneration stages around that loop. Keep the stage order hidden until the geometry and enrichment table are fixed.

## Gene coverage in the existing data

The earlier screen intersected Hallmarks with 2,359 highly variable genes. In the proposed screen, keep unambiguous genes with varying counts and at least one molecule in at least 1% of the 16,813 pooled L1/L2/L3 cells from the 22 time-course libraries. This threshold is a proposed practical filter. It has not been optimized for ring detection.

| Measure across the 50 Hallmarks | Historical features | Proposed eligible genes |
|---|---:|---:|
| Median genes per pathway | 29 | 130.5 |
| Range | 4–100 | 16–188 |
| Pathways with at least 100 genes | 1 | 30 |
| Androgen Response | 29 | 93 |

All 50 sets gain genes. The same 93 androgen genes also pass the filter applied separately in every one of the 20 existing draws of 1,100 pooled cells. More genes can add unrelated variation. Coverage alone cannot predict a change in sensitivity.

## Analysis to specify before scoring

1. **Choose cells once for all sets.** Use the first three existing balanced draws (49001–49003), each with 50 cells per library at 11 stages and two libraries per stage. Use the full cohort to freeze gene eligibility and the gene background. Keep the same cells even if a particular set is sparse. Apply no pathway-specific density filter. Treat overlapping draws as a check on sampling stability.
2. **Adjust counts once.** Start with the raw integer UMI matrix from [GSE146811](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE146811). Estimate each cell's relative depth from all counts. For each gene, estimate the expected count at that depth and scale the observed minus expected count by its negative-binomial standard deviation. Cache those [Pearson residuals](https://link.springer.com/article/10.1186/s13059-021-02451-7). Use the [pilot's moment estimate of gene dispersion](../pilot150/variants.py), recording any degeneracy. The synthetic pilot estimated depth from the supplied panel. A common depth estimate for all pathways is a proposed change to test.
3. **Fit geometry within each set.** For every real or random gene set, fit three PCs on its residuals. In that space, find each cell's 110 nearest neighbours, estimate their first local PC and take half a step towards their Gaussian-weighted mean perpendicular to that direction. Refit the neighbourhoods and directions for six simultaneous passes. Preserve exact duplicates without jitter. A collapsed neighbourhood has zero displacement. Use the [pilot diameter-normalized ring score](../pilot150/TABLES.md#ring-score-and-decisions) on the smoothed cloud. It rewards a long-lived loop and discounts competing loops. Use the median score across the three draws.
4. **Compare to matched genes.** Form the background from all eligible measured genes. Before seeing scores, bin genes by mean expression and fraction of cells with detectable expression. Check the matches, especially in sparse bins. For each pathway draw random sets without replacement within each set, matching the number of genes per bin. Allow overlap with the pathway under random assignment. Carry each sampled gene list across all three cell draws and compute the same median. Do not share a null distribution based on size alone when the bin counts differ.
5. **Calculate one probability per pathway.** With a fixed 9,999 random sets per pathway, use (1 + number of random medians at least as high as the pathway median) / 10,000. This [Monte Carlo upper tail](https://pubmed.ncbi.nlm.nih.gov/21044043/) assumes genes are exchangeable within matching bins under the specified null. Report every pathway, including failures. Use [Holm adjustment](https://web.mit.edu/r/current/lib/R/library/stats/html/p.adjust.html) across all 50 to control the chance of any false rejection at 5% given valid individual tests. Save gene lists, cell indices, scores, seeds and persistence diagrams for reuse. Do not choose the pipeline or the simulation budget by the androgen result.
6. **Interpret the loop.** Fit the weighted cHunter coordinate from the longest-lived class for supported pathways. Show the raw and smoothed point clouds, diagrams and stage order. Check whether castration and regeneration follow distinct routes, whether the late states approach intact, and whether results persist in L1 alone and across the two library series. These are internal checks. An enriched loop does not establish repeated cycling of individual cells.

## Checks before a full run

The [independent 150-gene pilot](../pilot150/RESULTS.md) detected 94/100 isolated cycles and 68/100 mixed cycles. It tested independent within-gene shuffling. The [matched phase comparison](../figures/pilot150/alignment/README.md) measures ordering on supplied panels. Neither experiment estimates the error rate of this matched-gene enrichment procedure.

First test the complete screen on synthetic data with background genes. Include small and large sets, variation in depth and detection, mixed programmes, and a strong open response that returns along the same path. Assess how often the method calls the open response and detects genuine loops. Compare with unsmoothed PCs at the same depth correction. Keep the older 29-gene analysis and global MAGIC as sensitivity analyses. A global cell graph can transfer structure from other genes and [imputation can induce correlations](https://pmc.ncbi.nlm.nih.gov/articles/PMC6415334/). Recompute the matched null for each alternative. The historical two-PC scores and probabilities cannot be transferred.

## Reproducing the coverage check

[coverage.csv](coverage.csv) records the size of each set at each step. `historical` counts genes in the archived highly variable feature list. `mapped` counts distinct mouse symbols. `unique_in_raw` retains symbols present exactly once in the raw matrix. `eligible_pooled` applies the expression filter to all 16,813 cells. The `draw_` fields summarize sizes when the filter is applied separately to each of 20 draws. `in_every_draw` and `in_any_draw` give the intersection and union sizes, respectively.

Use the [benchmark environment](../pilot150/README.md) with the original GEO count matrix and annotations in the benchmark downloads directory. Supply the archived Hallmark 2020 GMT, human-to-mouse map and historical luminal H5AD. The script checks the five source hashes. The historical H5AD supplies only the old feature names.

```bash
python -m benchmarks.enrichment.coverage --gmt "$GMT" --orthologs "$ORTHOLOGS" --legacy "$LUMINAL_H5AD"
```
