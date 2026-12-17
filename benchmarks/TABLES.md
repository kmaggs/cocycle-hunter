# Reading the benchmark data

The tables in `results/` separate three questions. The units differ, so averaging scores across datasets would have no interpretable meaning. All percentages in the text are fractions multiplied by 100. A **percentage-point difference** subtracts the fractions before multiplying by 100. Blanks mark inapplicable values. See [the protocol](PROTOCOL.md) and [the dated extensions](DIAGNOSTICS.md) for the timing of each comparison.

## Joins and methods

`task` combines a panel with a draw or fold identifier. For example, `mixed_19001` and `circle_19001` contain the same simulated cells and cycle. `cap_39001` and `cap_large_39001` have the same validation targets. `prostate_49001` and `prostate_legacy_49001` use the same L1 draw. The separate `luminal/` directory uses matching keys for the paired L1/L2/L3 draws. Keep the cohort directory in the join key. A method, measurement scale or adjustment can give more than one score per task.

| ID | Fit or readout |
|---|---|
| `chunter`, `chunter2` | Most persistent H1 coordinate on three or two principal components |
| `pca`, `pc1` | PC1–PC2 polar angle or linear first score from the same PCA fit |
| `dpt` | Diffusion pseudotime with a peripheral root chosen without collection labels |
| `chunter_su`, `chunter2_su`, `pca_su` | Separate spliced and unspliced columns, concatenated before normalization |
| `velocycle`, `velocycle200` | Phase model with 5,000 or 200 updates |
| `velocycle_s`, `velocycle_total` | Fibroblast input checks with spliced counts alone or the sum of both RNA species |
| `velocycle_pinned` | First-draw software check against the original VeloCycle wheel dependencies |
| `scprisma`, `scprisma_alpha` | Torch reconstruction with 100 steps. The former uses the tutorial heuristic and the latter uses empirical spectral fitting |
| `scprisma300`, `scprisma_numpy` | Empirical spectral fitting with 300 Torch steps or 100 NumPy steps on smaller panels |
| `scprisma_filter` | Native cycle filtering following the primary scPrisma ordering. This produces a matrix without a new order |

## Simulations

- `simulation.csv` has one row per ordering. `agreement` compares circular ranks with known phase, allowing a free origin and one reversal. `native` keeps the original angular spacing. Both range from 0 to 1 and measure the consistency of phase differences. Neither gives the percentage of correctly classified cells. `arc_gain` measures cross-validated fractional squared error reduction when the inferred rank order predicts the unrelated gradient. `arc_native` uses original angles. `arc_dcor` is distance correlation with the gradient. Lower gradient association is useful only when recovery of the intended cycle is high.
- `simulation_summary.csv` summarizes independent draws. `simulation_contrasts.csv` stores paired differences by method, with the direction indicated by `first` and `minus`. `mixture_change.csv` compares the mixed input to the isolated input within the same method. `lower` and `upper` are 95% percentile bootstrap limits for the mean of paired draw differences or individual method means. For paired contrasts here and in the marker tables, `positive` and `negative` count differences in each direction. We count an absolute difference of at most 10⁻¹² as a numerical tie. The continuous estimates use full precision.
- `periods.csv` and `switch_genes.csv` identify the complete periods and gene-level reference and fitted peaks in the recurrent model. `gene_agreement` permits one reversal of the gene order. `gene_aligned` fixes this sign by cell-phase alignment and `gene_native` uses the original peak angles.
- `mixture_joint.csv` counts post hoc paired comparisons within the same mixture. A higher phase score and a lower gradient score both favor the same method in `first_both` or `second_both`. In `first_phase_only` the first method recovers phase better while predicting more of the gradient. In `first_gradient_only` it predicts less of the gradient but recovers phase less accurately. A numerical tie on either outcome goes to `ties`. These five columns sum to `n`. The full and reduced panels are related and their counts should stay separate. The plot in `figures/joint.pdf` shows how large the paired differences are.
- `ring_tests.csv` compares the diameter-normalized topological score with 99 within-gene shuffles per dataset. `ring_summary.csv` counts nominal upper-tail probabilities at or below 0.05. The small and full analyses differ in both gene and cell count. `arc` and `shuffle` have no true cycle labels. Accidental agreement with pre-shuffle labels is a control only.
- `filter.csv` and `filter_summary.csv` use ridge regression on reduced mixed expression matrices, with held-out error measured relative to a training-mean baseline. Larger `arc_gain` is desirable **here** because this question concerns preserving useful noncyclic information in the residual data. Lower `cycle_gain` indicates removal of more predictable cyclic structure.

## Fibroblasts

- `cap_design.json` records training panels, exclusions and orientation genes. Select `scale=rank` and `adjustment=depth` for the primary readout. `markers.csv` reports gains for spliced and unspliced expression and fitted peaks in radians. A negative gain means the harmonic model predicted less well than the depth baseline. A positive signed offset means the spliced peak follows the unspliced peak under the independent S-to-G2/M convention.
- `anchors.csv` gives orientation strength and leave-one-anchor-out agreement. `marker_summary.csv` describes the pooled held-out genes from five folds. `marker_contrasts.csv` takes differences **within the same gene** before summarizing. Medians of differences need not equal differences of medians. Gene-level ranges reflect the marker panel and cannot estimate between-donor uncertainty.
- `adapter.csv` checks whether leaving the unspliced layer out of phase estimation changes the initialization, training history, fitted coefficients or phase. `proxy_rank_agreement` tests dependence on substituting total counts. These are input checks against the paired fit.

### How to reproduce a fibroblast score

Take **MKI67** on the small panel. It belongs to the first group of hidden genes (`cap_39001`). All 1,221 eligible cells contribute to learning an order from the remaining training genes. MKI67 does not enter that step or the calculation of sequencing depth.

We split those cells five ways. For each group, the other four groups train two regressions of log-normalized spliced MKI67 expression. One uses an intercept and log sequencing depth. The other adds the sine and cosine of the cell's position in the inferred circular order. Both predict expression for the same held-out cells. Each cell contributes exactly once to the prediction errors in `marker_errors.csv`.

For cHunter, squared errors sum to 801.23 with depth alone and 172.60 with depth and order. The fractional reduction is `1 − 172.60 / 801.23`, or **78.5%**. MKI67 was the second highest gain among the 73 genes for this method. The median was **43.2%** (TMPO), and the lowest was **4.7%** (CTCF). The primary summary gives each gene equal weight.

Run this example at the repository root with the published tables. It sums errors over cell folds before dividing and keeps negative gains.

```python
import pandas as pd

errors = pd.read_csv("benchmarks/results/marker_errors.csv")
totals = errors.groupby(["panel", "method", "gene"])[["depth_sse", "depth_phase_sse"]].sum()
gain = 1 - totals.depth_phase_sse / totals.depth_sse
print(totals.loc[("cap", "chunter", "MKI67")])
print(gain.loc[("cap", "chunter", "MKI67")])
print(gain.groupby(level=["panel", "method"]).median())
```

The cell folds assess prediction within this dataset. The gene folds ask whether the fitted order generalizes across markers. Neither split holds out a donor or measures absolute phase.

## Prostate

- `prostate_design.json` traces cohort and feature selection. `prostate.csv` gives scores per refit and `prostate_summary.csv` aggregates them. Higher `triplets` indicates more stage triples in chronological order. One sign is chosen per fit, so the expected optimized null agreement exceeds one half. `contrast` is the angular distance of late castration from intact minus that of late regeneration from intact, in radians. Positive values indicate a return. Linear median-rank distances are in different units.
- `stages.csv` and `stage_strength.csv` record stage directions, concentrations and dispersion where meaningful. Low resultant length makes a direction unstable. The within-library bootstrap keeps the fitted angles fixed. `overlap.csv` compares different fits on shared cells using rank agreement or absolute Spearman correlation for linear orders.
- `prostate_contrasts.csv` summarizes paired differences over the same draws. Triplet differences are fractions and angular contrasts are in radians. There are no angular contrasts for linear methods. These are descriptive comparisons.
- `stage_tests.csv` uses 19,999 shared permutations of whole stages. Only the four main rank-based tests on the main panel have `holm_4`. `prostate_exact.csv` and `exact_histogram.csv` check the rank-based calculations using all 1,814,400 distinct assignments up to rotation and reversal. Neither cells nor triples are independent replicate experiments.
- `luminal/libraries.csv` gives available and sampled subtypes by library and draw. `luminal/inputs.csv` shows cell exchanges and gained or lost genes. `luminal/paired.csv` and `luminal/summary.csv` use pooled minus L1. The shared scores restrict the readout to L1 cells common to the pair, keeping full-sample phase spacing. `omission_delta` is the pooled fit restricted to shared L1 cells minus the same fit evaluated on all cells. Order agreement on shared cells reranks this subset. The `native_` columns repeat the circular comparisons at the original angles. scPrisma returns an order with equal spacing by construction. These changes are descriptive.

## Audit trail

The optional `backend/` directory records numerical reproducibility of the three-PC cHunter and PCA orders on each input. `builds.json` identifies numerical libraries. `comparison.csv` gives agreement on ranks and original angles, maximum and root-mean-square residual angular error after one rotation and possible reversal, overall concentration, warning flags and H1 persistence diagnostics. The gap is the difference in lifetime between the two longest-lived classes. `estimates.npz` adds the cohort name before each prediction key. These replays use the same observations and contribute no new accuracy estimates.

`inputs.csv` records dimensions and two hashes for every task. `fits.csv` and `fit_summary.csv` describe solver outputs, timing and numerical diagnostics. `dependency_check.csv` compares the same VeloCycle model between installations. `fit_records.json.gz` preserves source digests, version strings, warning records and checkpoint hashes. `provenance.json` records the software check and a fresh regeneration of the primary and pooled inputs. `SHA256SUMS` covers the release. The original count matrices remain in the source repositories.

For example, recompute the primary mixture score on draw 19001 from the checkout after installing the benchmark environment.

```python
import numpy as np
from benchmarks.phase_metrics import circular_agreement
from benchmarks.storage import OUT

with np.load(OUT / "references.npz") as ref, np.load(OUT / "estimates.npz") as est:
    for method in ("chunter", "pca", "velocycle", "scprisma", "scprisma_alpha"):
        phase = est[f"mixed_19001__{method}__phase"]
        truth = ref["mixed_19001__phase"]
        print(method, circular_agreement(phase, truth))
```

The compressed prediction archives use `task__method__field` keys. The reference archives use `task__field`. Hashed identifiers permit alignment within each archive and between the two prostate cohorts. Training histories in `losses.npz` use `task__method`. The pooled cohort has its own prediction, reference and loss archives. Use the [reproduction and verification commands](README.md) to check all tasks.
