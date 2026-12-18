# How to read the synthetic tables

Open [the tables folder](../figures/pilot150/tables). The files `projections_600_by_draw.csv`, `projection_600_summary.csv` and `projection_600_pairs.csv` apply the 3,000-cell projection diagnostic to every independent 600-cell positive. This additional exploratory comparison uses the stronger local PCA method as the target and axes from each named embedding as the reference.

The raw tables use fractions, radians for phase arrays, degrees for the 90% arc, and full numerical precision. Reports round only at display time. Blank entries mean that quantity does not apply. A polar angle has no persistence diagram.

## One row per dataset

The key is `split, cells, seed, panel, genes, method`. The 600-cell reanalysis and the 3,000-cell internal comparisons reuse the original draws. The 600-cell confirmation and the 3,000-cell evaluation use distinct new simulations. A draw contributes one result per condition and recipe. Do not treat cells, methods or conditions within a draw as independent replicates.

| Panel | What was simulated | Meaning of a call |
|---|---|---|
| `shuffle` | Each of 150 cyclic genes independently shuffled across cells | False positive for a cycle |
| `arc` | The lower 3,000 of 6,000 independently simulated phases, randomly reordered, then the designated row subset | False positive on an open trajectory |
| `gradient_noise` | The gradient plus 150 independently shuffled cyclic genes, in the same column order as the mixed panel | False positive with the width of the mixture |
| `noise300` | All 300 mixed columns shuffled separately | Calibration control for the larger panel |
| `cycle` | A single genuine cycle measured by 150 genes | Detection of a positive dataset |
| `mixed` | The cyclic genes and 150 independent gradient genes | Detection in the presence of a distinct programme |
| `transfer` | Development only. Shuffle the first 150 targets but keep the other 150 cyclic genes intact for graph construction | Diagnostic of information supplied by extra genes |

The generator in [simulate.py](../simulate.py) randomly orders genes and cells before taking subsets. A simulated gradient is an open arc, not a general model of a biological trajectory. These tests do not control for every alternative to a cycle. The gene panel is supplied. No method discovers its identity in this experiment.

## Geometry and phase

| Field | Definition |
|---|---|
| `native` | Mean cosine agreement of fitted and simulated angles after choosing one global rotation and optional reversal. Equivalently, take the larger modulus of the two mean complex exponentials of the angle sum and difference. Range 0 to 1. Larger is better. This includes angular spacing. |
| `rank` | Apply the same agreement to both sets of circular ranks. Each rank becomes 2π times its zero-based rank divided by the number of cells. Ties receive the mean rank. This score ignores most spacing errors. |
| `arc90` | Width in degrees of the shortest circular arc containing at least 90% of fitted angles. A small value means phase collapses into a narrow region even if ranks appear useful. |
| `leakage` | One minus the ratio of two pooled five-fold sums of squared errors predicting the known independent gradient. The numerator adds sine and cosine of ranked phase to the intercept. The denominator uses training means only. Lower is better. A negative result means worse held-out prediction. This checks one harmonic and does not establish statistical independence. Only the regression is cross-fitted. |
| `leakage_native` | As above, using the original angles in place of ranks. |
| `birth`, `death`, `top` | Distance where the longest one-dimensional loop appears and disappears, and their difference. H₁ refers to loop features in the Vietoris–Rips filtration. Each point in a persistence diagram represents an interval. |
| `ratio` | Longest lifetime divided by second longest. It is a diagnostic of prominence and has no significance threshold here. |
| `top_over_diameter` | Longest lifetime divided by the largest pairwise distance. |
| `support`, `isolated` | Fraction of cells in the largest connected component and count of singletons at the midpoint distance. Components need not share an angular origin. No singletons are excluded when scoring. |
| `engine`, `dimensions` | Ripser, the checked low-memory reduction, or the angle of a two-axis projection. Dimensions indicate coordinates used for phase, even when a figure only has three axes. |
| `projection`, `axes` | Projection codes 12, 13 and 23 select coordinate pairs. The radius rule chooses the pair with least standard deviation of radius divided by mean radius. The axes field records the chosen pair. No simulated label is used to choose it. |

The primary phase fit uses the longest finite H₁ interval with coefficients modulo three. cHunter integrates the cocycle at the interval midpoint with the original weighted least-squares solver, `weight_ft_0(k=3, alpha=0.2)`. The solver returns angles before any display alignment. Selecting one loop cannot guarantee that it captures the intended programme.

## Ring score and decisions

Let the loop lifetimes sorted from largest to smallest be L₁, L₂, …, and let D be the maximum pairwise distance in the actual fitted geometry. The diameter-normalized score `ring` is

```text
(L₁ − L₂/2 − L₃/4 − L₄/8 − …) / (D × √3 / 2)
```

An empty diagram scores zero. This is the existing [diameter score](../statistics.py). The ratio of the top two lifetimes is distinct from this score.

- `ring_by_draw.csv` holds the observed score, 99 permutations, the count `at_least_observed` of shuffled scores at least as large as the observation, and the Monte Carlo p-value `p = (1 + at_least_observed) / 100`. Ties count against the observation. `positive` is 1 exactly when p ≤ 0.05. This uses one nominal test per draw and method. A family of selected gene sets would require a separate multiplicity strategy.
- `permutation_scores.csv.gz` preserves the observed and 99 shuffled scores for every comparison. Each permutation starts from unnormalized counts. The full transformation is fitted again. All methods on a panel share the same stream. A global rotation, phase labels, velocity estimates and prior fitted coordinates play no part in this calculation.
- `ring_summary.csv` gives calls out of draws, their fraction, the median score and p-value across draws, and 95% Wilson intervals for the call fraction. A small number of controls cannot establish a population false positive rate of zero. `reanalysis.csv` and `replication.csv` isolate the original 600-cell and fresh 3,000-cell results. `replication_by_draw.csv` retains individual calls for the latter.
- `ring_pairs.csv` compares each alternative with the original within draw. The four counts classify whether both, only the new method, only the original, or neither called the panel. The difference in call fractions is method minus original. It is favourable when positive on true cycles and negative on controls.
- `calibration_by_draw.csv` and `calibration_summary.csv` use a separate reference set of negative simulations. For each method and width, take the larger of the second-highest of 39 shuffled and the second-highest of 39 gradient-control scores. `own_second_highest` is the family-specific contribution, `cutoff` is their maximum. Require a strictly larger score. This calibration is distinct from each dataset's permutation p-value. The 150-gene threshold is never used for a 300-gene panel.
- The 600-cell comparison is also reproducible on its own through [empirical.py](empirical.py). Its independent export contains calls, rates, differences, all permutation vectors and a LaTeX table.

## Phase summaries and uncertainty

`phase_by_draw.csv` contains all positive-panel phase observations used for comparisons, including failed ring calls. `phase_summary.csv` gives arithmetic means across the prespecified simulation draws. Columns ending in `_min` or `_max` give the sample extrema. `missing_phase` counts unscorable fits, and `draws` counts attempted draws. `phase_by_call.csv` additionally conditions on the test result for descriptive use only. These subsets are selected on the data. Use the unconditional means for method comparisons.

`phase_pairs.csv`, `paired_3000.csv` and `projection_pairs.csv` give mean paired differences, always target method minus reference. For the projection comparisons the target is local PCA followed by cHunter and the reference is the named projection. `better` counts positive differences for agreement and negative differences for leakage. `planned_pairs` counts attempted pairs and `pairs` or `n` counts evaluable pairs. Lower and upper bounds are the 2.5th and 97.5th percentiles of 10,000 bootstrap means resampling paired simulations, with seed 59001. These describe sampling variability for one generator and do not adjust for exploratory screening.

`local_vs_mean.csv` gives the paired difference in call rates for local PCA minus ordinary local averaging, using the same count adjustment, neighbourhood size and number of passes. Here `method_only` counts local PCA alone and `mean_only` counts ordinary averaging alone. A positive difference means more calls. This helps on the positive geometries and hurts on the negative ones. This diagnostic was added after viewing partial results.

`fits_3000.csv` contains all large-panel measurements and derived direct angles. `summary_3000.csv`, `internal.csv` and `development.csv` separate the fresh 20, internal 19 and initial single draw. `internal_controls.csv` restricts paired score contrasts to the width-matched, isolated 150-gene panel. `larger` counts draws where the true cycle scored above the named control. `projection_summary.csv` and `projections_by_draw.csv` compare axis choices. `illustrations.csv` and `illustrations_600.csv` identify example selection. `ring_examples.csv` identifies the first complete success shown separately. `all_five_correct` flags draws where the adjusted local PCA method calls both positives and none of the three controls. `first_correct` flags the lowest seed satisfying this condition. Typical means closest to the median raw agreement. Weakest means lowest raw agreement. Ties go to the lower seed.

`precision_scores.csv` records the maximum coordinate change and score differences when storing the simulator's integer-valued counts as int32 instead of float32. `precision_calls.csv` compares resulting calibration decisions after recomputing both cutoffs and test scores. No expression values were rounded to generate an effect.

## Method names

- `base` uses log1p of counts per 10,000 and the first three ordinary principal components. A `polar_` prefix denotes the ordinary arctangent of the first two coordinates of the named cloud. Axes are chosen before phase alignment.
- `gene_robustnb` is the count adjustment. For each cell, use the geometric mean of one plus its gene counts, normalized to average one across cells. Expected counts μ are this size factor times each gene's total divided by the sum of factors. For each gene estimate φ as the nonnegative part of Σ[(count − μ)² − μ] / Σμ². Use (count − μ) / √(μ + φμ²), take three PCs and match their root mean squared distance from the centre to the original cloud. This is a pilot variant related to [analytic Pearson residuals](https://link.springer.com/article/10.1186/s13059-021-02451-7). The size factors and dispersion estimates here are specific to this pilot.
- `normal_k_t`, `mean_k_t` and `plane_k_t` mean k nearest other cells for t passes. Recompute Gaussian weights with the kth distance as standard deviation, then take simultaneous half steps towards the local weighted mean. Normal preserves the first local PC, mean preserves no direction and plane preserves two local PCs. A fourth number specifies a separate local tangent neighbourhood. This approach draws on [manifold blurring mean shift](https://iacl.ece.jhu.edu/proceedings/cvpr2010/papers/0977.pdf).
- `diff_binary_k_t_d` uses the undirected union of k nearest neighbours in the three input PCs. Multiply the first d nonconstant right eigenvectors of the transition matrix by their eigenvalues to the power t. Use all d coordinates at the matched root mean square radius. The `first3` diagnostic retains the first three and rematches the radius. The `adaptive` variant uses local kernel bandwidths and `density` additionally divides edge weights by products of endpoint degrees. `res_binary` uses the truncated corrected-resistance weighting λ/√(1−λ). These are variants of [spectral distances for persistent homology](https://arxiv.org/abs/2311.03087).
- `dtm_k` is a [distance-to-measure filtration](https://arxiv.org/abs/1811.04757). The weight w is the root mean square of k nearest distances including self. Each off-diagonal edge uses the maximum of 2wᵢ, 2wⱼ and distance + wᵢ + wⱼ. The displayed PC coordinates alone cannot encode those filtration delays.
- `magic_k_t_d` fits the [MAGIC](https://magic.readthedocs.io/en/stable/) operator with k neighbours, t applications and d PCs, using the same 150 targets. `global` adds 150 genes for the graph only. This changes how much information is available. Additional exploratory count transforms are specified in [variants.py](variants.py). A `fixed` prefix uses constant size factors as a simulation-only check.
- [low_memory.py](low_memory.py) computes F₃ intervals with a [reduced Rips construction](https://arxiv.org/abs/2412.07805). Every observed and first shuffled permutation diagram is checked with another implementation. Only selected dense six-pass fits can use its cocycle, and only for a unique longest bar with unique death, a single live bar at the midpoint and unchanged threshold membership across distance precision. Otherwise the phase calculation uses Ripser directly. Every cHunter phase uses the original package solver.
