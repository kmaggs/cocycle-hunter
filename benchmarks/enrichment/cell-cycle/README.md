# Cell-cycle geometry in prostate regeneration

**The clearest loops appeared during early regeneration.** The original marker panel, E2F Targets and G2/M Checkpoint each scored higher in the early window than in the same-sized sample across all stages on all three draws. A branch and incomplete loops remain visible. These are descriptive checks on one study, without a significance test or an independent cell-phase reference.

[Original 25 genes](original.png) · [E2F](e2f.png) · [G2/M](g2m.png) · [Mitotic spindle](spindle.png)

![Cell-cycle markers in three early-window samples before and after smoothing](original.png)

[Follow-up using early-regeneration HVGs and all 6,065 cells](early-hvg/README.md)

## Samples and measurements

We reused the [androgen pilot](../androgen-pilot/README.md) whole-transcriptome depth adjustment, pooled luminal cells and three 1,100-cell draws. Each draw has 50 cells per library in 11 stages with two libraries per stage. The early window follows notebook cell 21 in Karthaus cell-cycle analysis and retains castration day 28 and regeneration days 1, 2, 3 and 7 (500 cells). The archived filtered object contains only the first four stages. We also examined those four stages (400 cells) without reproducing its density trimming. The equal-size all-stage control retains 22 or 23 cells in each of the 22 libraries (500 total), with 226–228 cells in common with the corresponding early sample.

For each set and window we refit PC1–3 and applied six local PCA passes with 10% neighbours and half steps. All cells remain in the fit, including duplicates. A collapsed neighbourhood has zero displacement. The [ring score](../../pilot150/TABLES.md#ring-score-and-decisions) measures prominence of the longest-lived loop relative to competing loops and the diameter. Larger values indicate a stronger loop. Entries are medians of three overlapping draws.

| Panel | Genes | All stages, 500 smoothed | Early, 500 before | Early, 500 smoothed | First four early stages, 400 smoothed |
|---|---:|---:|---:|---:|---:|
| Original marker panel | 25 | 0.013 | 0.030 | 0.088 | 0.059 |
| E2F Targets | 187 | 0.014 | 0.012 | 0.074 | 0.064 |
| G2/M Checkpoint | 181 | 0.006 | 0.023 | 0.056 | 0.113 |
| Mitotic Spindle | 188 | 0.008 | 0.011 | 0.013 | 0.011 |

The 25 markers came from the original filtered prostate cell-cycle object. The Hallmark sets used the pooled 1% detection filter. For each plot, separately average the residuals of S and G2/M markers from the Regev list after excluding all fitted genes. Blue indicates higher S expression and orange higher G2/M. The static plots use the difference, with saturation at ±1.25. These markers provide a biological cross-check. Their expression can covary with the fitted genes. The two marker sets for the original panel contain 30 and 36 genes.

## Does global MAGIC matter?

The archived preprocessing stores both log-transformed expression and the result of global MAGIC with four neighbours and one diffusion step. The original dedicated cell-cycle analysis used the log layer. In the diagnostic below each pair uses the same cells and 25 genes, refitting PC1–3 on the two layers. Both columns include the same local smoothing. These layers differ from the residuals above.

| Early sample | Pre-MAGIC log expression | After global MAGIC |
|---|---:|---:|
| 1 | 0.148 | 0.137 |
| 2 | 0.138 | 0.016 |
| 3 | 0.211 | 0.064 |

This supports possible attenuation by stacking the smoothers in the early window. Before local smoothing the median was 0.023 on log expression and 0.029 after MAGIC. Across all 1,100 cells the corresponding medians after local smoothing were 0.009 and 0.013. These checks do not establish why the original pathway ranking omitted cell cycle. That ranking used different sets, filtering, dimensions and scoring.

## Reproduction and data

[Primary scores](scores.csv) and [controls](controls.csv) give sample-level values. `all`, `balanced`, `early` and `archive` denote 1,100, 500 across all stages, 500 in the notebook window and 400 in the four archived stages. `before` and `after` refer to local smoothing. Diameter is maximum pairwise distance. Longest and second are the two largest loop lifetimes. [Geometry](geometry.npz) and [control geometry](controls.npz) store cell coordinates by panel, draw, window, method if applicable, and smoothing status. The suffix `_h` denotes birth and death distances. Row indices refer to the original draws. Stages and subtype follow the androgen archive. The arrays with suffixes `_s` and `_g2m` record mean residuals for the held-out markers listed under the corresponding `_genes` keys.

After preparing the [androgen inputs](../androgen-pilot/README.md), supply the archived Hallmark GMT, mouse ortholog map, filtered cell-cycle H5AD and original luminal H5AD. All four sources are hash-checked.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.cell_cycle --gmt "$GMT" --orthologs "$ORTHOLOGS" --legacy "$REGEN_FILTERED"
python -m benchmarks.enrichment.cycle_controls "$LUMINAL_H5AD"
python -m benchmarks.enrichment.cycle_plot
```
