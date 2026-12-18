# Which pathways show a loop during prostate regeneration?

**Early E2F Targets is the most consistent finding.** It ranked first among 50 Hallmarks during early regeneration, first again with all 6,065 early cells, and 49th across all stages. In a check that kept the E2F genes from the whole-series HVG list (42 genes), its early rank was still second.

**All-stage Androgen Response depends on how expression is processed.** It ranked 20th under the primary rule, third with the broader expression filter and first with the historical two-step transform and reselected genes. All three used the same cells, three PCs and local PCA smoothing without global MAGIC. In the last comparison, early E2F also ranked first and G2-M Checkpoint ranked second.

[Rotate the point clouds](figures/explore.html) · [All 50 primary rankings](screen/primary.csv) · [All settings](screen/rankings.csv) · [Methods, score definitions and replay](METHODS.md)

The interactive view works offline. Open `figures/explore.html` in a browser from the checkout with `cloud-data.js` alongside it. Choose either time window and any of ten draws per pathway. For four focal pathways the first draw also offers alternative preprocessing.

## Main results

The [pilot decision](pilot/choice.json) fixed three centred, unscaled principal components (PCs) without trimming before the [full screen](SCREEN_PLAN.md). The primary input uses one log of depth-normalized counts and selects highly variable genes (HVGs) within each window. Every pathway gets the same 1,100 cells in a draw.

**Rank** orders the 50 pathways by median ring score over ten draws, highest first. **Top five** counts draws ranked 1–5 on that draw alone. **Ring score** measures how far the longest-lived loop stands above competing loops relative to the cloud diameter. The [exact definition](METHODS.md#geometry-and-scores) also explains why one component changing can move the score. The ten draws contain overlapping cells and libraries.

| Window | Pathway | Genes | Median score | Rank | Draw ranks | Top five |
|---|---|---:|---:|---:|---:|---:|
| All stages | Xenobiotic Metabolism | 33 | 0.088 | 1 | 1–26 | 5/10 |
| All stages | Androgen Response | 23 | 0.036 | 20 | 4–39 | 1/10 |
| All stages | Mitotic Spindle | 25 | 0.045 | 13 | 7–39 | 0/10 |
| All stages | G2-M Checkpoint | 41 | 0.012 | 46 | 30–49 | 0/10 |
| All stages | E2F Targets | 42 | 0.007 | 49 | 38–48 | 0/10 |
| Early | E2F Targets | 58 | 0.109 | 1 | 1–25 | 6/10 |
| Early | Androgen Response | 32 | 0.073 | 3 | 2–35 | 4/10 |
| Early | G2-M Checkpoint | 59 | 0.047 | 13 | 7–50 | 0/10 |
| Early | Mitotic Spindle | 32 | 0.011 | 46 | 32–48 | 0/10 |

A pathway can rank first by median without winning every sample. The all-stage leader reached the top five in half the draws. A pathway's median-score rank can also fall outside its range of draw ranks because the other pathways change places.

![Sample ranks and median-score ranks under each setting](figures/ranks.png)

### What the two hyperparameters changed

- **Dimension.** Three PCs were a near-tie choice with two in development. The small held-out check favoured three on the weakest of three simulated cycle-versus-control comparisons. On real cells, early E2F ranked 2nd, 1st and 1st at two, three and five PCs. All-stage androgen ranked 26th, 20th and 3rd. Its five-PC fit made the top five in only two draws and its stage ordering did not improve.
- **Trimming.** Removing up to 2% of sparse cells after smoothing raised the 93-gene androgen pilot median from 0.102 to 0.203. It also raised scores on filled disks and open arcs. In the paired screen on primary genes it moved all-stage androgen from 20th to 27th and early E2F from 1st to 17th. Four of ten trimmed early E2F coordinates failed the winding check. Their ring scores remain in the rankings.
- **Smoothing.** Before smoothing, early E2F ranked second and all-stage androgen ranked 42nd. Smoothing raised the median score for 48/50 sets across all stages and 47/50 early. This broad increase makes the relative rankings and negative controls important.

[Paired synthetic and biological pilot](PILOT_RESULTS.md) · [Examples at two, three and five PCs](figures/dimensions.png) · [Density and centre points](figures/trimming.png)

## What changes with the expression transform?

Each pair below uses three PCs and no trimming. Numbers in parentheses count top-five draws. The primary comparison and all paired alternatives leave out MAGIC.

| Rule | Androgen, all stages | E2F, early | G2-M, early |
|---|---:|---:|---:|
| Single log, window HVGs | 20 (1/10) | 1 (6/10) | 13 (0/10) |
| Single log, detected in ≥1% | 3 (5/10) | 4 (6/10) | 31 (0/10) |
| Second log, keep primary HVGs | 3 (8/10) | 1 (10/10) | 2 (6/10) |
| Second log, reselect HVGs | 1 (9/10) | 1 (10/10) | 2 (6/10) |

For all-stage androgen, rescaling the single-log rows alone raised the rank to 9th. Adding the second log on the same 23 genes raised it to 3rd. Reselecting HVGs retained 29 genes and gave 1st. The transformation and feature changes both contribute. The two-step reselected result shows that a top placement is possible without global MAGIC in this dataset. The pilot did not establish the two-step transform as preferable for future studies.

The following examples use **draw 1 throughout**. They show the same points and scale before and after smoothing within a row. The dark trace represents a loop verified against the longest-lived class. Each red diamond marks the longest-lived feature of the one-dimensional persistence diagram (H₁).

![All-stage androgen comparison on 23, 93 and 29 genes](figures/androgen.png)

**Stage order is a separate question.** For each supported coordinate, this is the fraction of 165 triples of treatment stages arranged in chronological order around the circle after choosing one global orientation. The primary median was 0.836 over nine successful coordinates. Draw 49007 failed the winding check. With the second log the medians were 0.842 on the same genes and 0.891 with reselected genes, each over ten successful fits. On the nine paired valid draws, the median change was 0.000 and +0.109 respectively. Five PCs gave 0.727 and the broad 93-gene rule gave 0.782. High ring rank and accurate ordering can diverge.

![Early E2F comparison on 58 and 55 genes](figures/e2f.png)

**Early cell-cycle interpretation.** The primary E2F coordinate passed the winding check and covered every sampled cell on all ten draws. The shortest arc containing 90% of the cells had median length 143° out of 360°, so support was uneven. In the [paired marker check](DIAGNOSTICS.md), 18 S-phase and 27 G2/M genes were disjoint from every early fit under either HVG rule. With one log the fitted coordinate explained a median 57% and 51% of their within-library marker variation respectively. Their fitted peaks were a median 41° apart. With two steps and reselected HVGs, these became 63%, 50% and 64°. This supports cell-cycle-associated structure. Common proliferation effects, uneven sampling and the lack of measured phase labels limit stronger interpretations.

![Marker expression and fitted peaks](figures/markers.png)

**More cells.** When all 6,065 early cells were analysed together, E2F ranked first with the single log (0.090) and first with the two-step transform and reselected HVGs (0.252). G2-M ranked 20th and 4th. These are one-off fits with the original library abundances and 606 neighbours. They change both sample size and composition. They cannot establish that extra cells always improve recovery.

## What happened to the paper pipeline?

The separate [historical replay](historical/) used the 17,444-cell cohort including 631 extra baseline cells, global MAGIC, two density filters, two pathway PCs and the paper's exponent-99 score. All ten printed scores reproduced at four decimal places. These scores use a different definition from the local results above.

| Historical analysis | Androgen genes | Score | Rank |
|---|---:|---:|---:|
| Archived March MAGIC matrix | 29 | 0.1629 | 1 |
| Refit MAGIC on March two-step input | 29 | 0.1429 | 1 |
| Single log, keep original features | 29 | 0.0119 | 8 |
| Single log, reselect features | 24 | 0.0080 | 17 |

The two refits on the same historical 29 genes retained only 444 of 1,933 cells in common after global filtering and 396 of 1,835 for the final androgen panel. The [post hoc crossed check](historical/crossed.csv) used both sets of cell indices for all pathways. With the two-step cell selections, the two-step expression ranked 1st and single-log expression 14th. With single-log selections those ranks were 12th and 8th. The historical result depends on the combination of transform, graph and sampling. Even equal gene counts can hide a change. The two-step local screen and March each retained 29 androgen genes with 28 shared. Only March retained Pgm3 and only the local panel retained Abcc4.

## Scope for a paper

The defensible finding is that an unsupervised loop ranking within a predefined collection prioritized E2F Targets during early regeneration. For androgen response, show both the primary result and the strong preprocessing dependence. A single historical result cannot establish robustness across transforms.

The panel size and score had Spearman rank correlation 0.36 across all stages and 0.65 early. The windows overlap, the controls in the small single-log pilot separated poorly in some simulations, and expression-based cell-cycle markers do not supply independent phase labels. This screen supplies **descriptive rankings only**. No matched-gene p-values or adjusted significance calls were calculated here. It does not by itself compare phase estimators or demonstrate superiority over VeloCycle, scPrisma or a PCA angle baseline.

![Retained panel size and ring score](figures/size.png)

[Complete paired scores](screen/scores.csv.gz) · [Per-setting ranks and quartiles](screen/rankings.csv) · [Gene lists](diagnostics/genes.csv.gz) · [Definitions and reanalysis](METHODS.md)
