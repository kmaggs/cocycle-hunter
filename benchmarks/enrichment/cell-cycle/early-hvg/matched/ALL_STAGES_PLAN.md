# Why might the loop weaken across all stages?

**Plan only.** The matched gene-set test uses only the early window. The comparisons below come from earlier saved analyses.

## What the existing results suggest

**Cell composition matters.** In the [earlier count-residual comparison](../../README.md), the original 25 genes gave a median smoothed ring score of 0.088 in early regeneration and 0.013 across all stages. Both samples had 500 cells. Sampling across stages left only 226–228 cells from the early window in those samples. Early-window membership does not imply active cycling. More total cells might improve sampling of rare phases, but the fraction of cycling cells, the PCA basis and the smoothing neighbourhood also matter.

**Which genes survive filtering matters.** In the original log-expression layer before MAGIC, the 48-gene list retains the original 25 markers and adds 23. The same three early samples give the following smoothed ring scores. The [25-gene controls](../../controls.csv) and [early-HVG samples](../scores.csv) use the same cells in the same order. The 25 shared genes have identical expression values in both archives across the 6,065 early cells.

| Early sample | Original 25 | Early 48 | Early 71 | Early 251 |
|---|---:|---:|---:|---:|
| 49001 | 0.148 | 0.368 | 0.403 | 0.175 |
| 49002 | 0.138 | 0.141 | 0.154 | 0.024 |
| 49003 | 0.211 | 0.231 | 0.236 | 0.234 |
| Median | 0.148 | 0.231 | 0.236 | 0.175 |

The 48-gene panel gives a higher score than the original 25 in each sample. The paired changes are +0.220, +0.003 and +0.020, so most of the increase comes from sample 1. The median of the paired changes is +0.020. The 251-gene set includes all 71 and all 48, but the median score falls. This is consistent with extra genes introducing enough variation to change what PC1–3 capture. It does not isolate the effect of gene count. Compare values only within each expression layer.

## Minimal future checks

1. **Stage mixture and choice of genes.** Start with the same 500 early cells and the existing 1,100-cell sample containing them plus 600 cells from the other six stages. Cross the original 25 and early 48 on both groups. Use log expression before MAGIC and hold the processing fixed. Compare 50 neighbours throughout as well as the original 10% rule. The 48-gene set is deliberately informed by the early window, so this tests transfer of a fixed panel.
2. **Cell count.** With the gene list fixed, compare nested 1,100- and 2,200-cell samples covering all stages, with 50 and 100 cells per library, respectively. Hold the stage proportions fixed. Keep the neighbourhood comparison because at 10% the number of neighbours grows with cell count. Check the coverage of S and G2/M markers excluded from fitting.
3. **Gene count versus identity.** If the 48 help, compare the original 25 with random subsets of 25 from the same 48 on the same cells. If most subsets outperform the original 25, the omitted genes are a plausible explanation. If the subsets generally fall short of 48, aggregating more markers may be helping.

Use repeated paired samples to describe sensitivity. If the goal becomes a formal all-stage enrichment claim, specify a fresh matched background for that population and account for gene selection. These checks reuse early cells and would not provide independent biological replication. None of these proposed analyses was run as part of this test.
