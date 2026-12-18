# Early-regeneration matched gene sets

**Question.** How often do other sets of early-window highly variable genes show a loop at least as prominent as the one in each [cell-cycle panel](../README.md) after local PCA smoothing?

This exploratory test uses the three already-inspected panels. Its reference distribution conditions on the chosen cells, gene selection, preprocessing and matching rules. A small tail probability would show that those panels stand out among matched sets in this dataset. It could arise from coordinated expression, stage differences or changing cell composition. A trajectory measured over time or independent phase labels would be needed to validate the biological interpretation.

## Design fixed for the random draws

- Use the same 6,065 early-window luminal cells and original log expression as in the paired plots. The window is castration day 28 and regeneration days 1, 2, 3 and 7. Retain all 2,496 HVGs computed within that window. The gene sets are nested, with 48, 71 and 251 genes.
- For each eligible gene, compute mean log expression and the fraction of cells with nonzero expression. Divide each variable into 20 quantile bins, grouping equal values together. A matching stratum is the pair of bin indices.
- Use NumPy's default generator with seed (20261218, 6065). For each of 99 draws, permute gene labels within every stratum. Apply the same permutation to the three panels. This preserves sizes, bin counts, and overlap between panels. Each gene appears at most once within a set. Inclusion of some original members is allowed. Each gene's expression vector across cells stays intact.
- Recompute centred, unscaled PC1–3 for each set. Run six local PCA half-steps using 606 neighbours. Measure the same Euclidean Vietoris–Rips H₁ diagram over the field of three elements and the same diameter-scaled ring score before and after smoothing. Use all cells, no MAGIC and no density filtering. Repeat the observed calculations and require exact agreement with the saved coordinates and diagrams before scoring the random draws.
- The primary statistic is the **smoothed ring score**, which measures how strongly the longest-lived loop stands out relative to competing loops and the diameter. The one-sided Monte Carlo p-value is (1 + number of matched scores at least as high as the observed score) / 100. Apply Holm correction over the three panels with a family threshold of 0.05. This correction covers only the three post-smoothing comparisons. Earlier exploration of time windows, gene lists and smoothing parameters lies outside it.
- Report the unsmoothed score and the gain (after minus before) as descriptive comparisons. A larger ring score can occur under smoothing of unrelated gene sets. The same random sets are paired across states. Neither the cells nor the 99 sets constitute additional biological replicates.

## Matching checks

The 2,496 early HVGs occupy 79 joint bins. The three panels occupy 22, 26 and 52 bins respectively, with at least four eligible genes in each occupied bin. No panel exhausts any of its bins. Expression and detection are matched within bins, so their exact averages can differ.

| Panel | Mean log expression, observed / median matched | Detection, observed / median matched | Median genes shared with original panel |
|---|---:|---:|---:|
| Small | 0.315 / 0.310 | 30.4% / 30.2% | 6 |
| Medium | 0.342 / 0.342 | 31.4% / 31.3% | 9 |
| Large | 0.383 / 0.395 | 34.0% / 34.1% | 37 |

The large panel has slightly lower mean log expression (0.38282) than every matched set (0.38349 to 0.42184). The Small and Medium means lie inside their matched ranges. This comparison does not match genes on coexpression, functional annotation or their stage-specific profiles. The reference hypothesis treats membership as exchangeable within the expression and detection bins.

The saved [draws](draws.npz) contain each gene list and the matching features. Row zero is the observed panel. The other 99 rows share permutation numbers across the panels. The SHA-256 of the design archive used by the workers was `c29717348036656e2fed2ccc6cf4475892cbd218b68e4e87386a2c565d54e012`.
