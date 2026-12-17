# Analysis details and supplementary checks

Recorded while the first simulations were fitting on 17 December 2026, after inspecting numerical diagnostics and before tabulating the comparison endpoints. These checks extend [the protocol](PROTOCOL.md). Keep every primary result regardless of the supplementary checks.

## Numerics and scope

- Inspect raw phase concentration, largest circular gap, ties (including phases rounded to six decimals in radians), row coverage, soft assignment errors and VeloCycle loss traces. Ranks can stretch nearly constant angles into an apparent cycle. Give the unranked readouts alongside the rank readouts. Distinguish an order returned by an algorithm from evidence that the input contains a ring.
- The first 3,000-cell scPrisma Torch fit had a maximum soft column-sum deviation over 44, despite a valid rounded permutation. Add the authors' [NumPy tutorial](https://github.com/nitzanlab/scPrisma/blob/b7bc40b7277654b917f0dae45f65935fdd3328d4/tutorials/cpu/tutorial_de_novo_reconstruction.ipynb) settings (100 iterations, optimized alpha, CPU, float64) on all 600-cell controls, switch trajectories, both fibroblast panels and both prostate panels. This changes several settings together. Report the result separately and check both soft errors and hard permutations. The full 3,000-cell comparisons retain the prespecified Torch implementation. Use unmodified upstream solvers.
- Large and small fibroblast panels share the same input cell pool, validation targets and cell folds before zero-panel exclusions. The smaller panels lose one or two cells per fold. Derive both normalization depths over all QC-eligible genes outside the orientation and validation sets, including exclusion of aliases. Apply the same baseline for scoring all methods, even in the total-count sensitivity. Use the fold-specific common rows for each panel.

## Scoring details

- Simulations use the biased sample distance correlation between the point on the unit circle and the scalar arc coordinate, with Euclidean distances. Use the full sample. For the switch, take each gene's peak of noiseless RNA per complete period, then the circular mean across periods. Fit a first harmonic to log1p of each raw transcript count against the inferred phase. Compare observed and reference gene peak order, with a sensitivity that only permits the orientation selected from the cell alignment. The gene estimator is common to all methods.
- For the 600-cell negative and positive controls report the diameter-normalized ring score on three PCs. Given decreasing H1 lifetimes, subtract the sum of subsequent lifetimes weighted by successive powers of one half from the first lifetime. Divide by the point-cloud diameter times sqrt(3)/2. Compare each draw to 99 within-gene row permutations (permuting counts, recomputing depth and PCs). Use the upper-tail plus-one rank. This diagnostic tests for organization beyond independently shuffled genes. It is distinct from random gene-set enrichment and is not a specific test against every noncyclic manifold.
- On reduced mixtures, compare the scPrisma filtered matrix to its unfiltered input and to residuals after subtracting an intercept and a first harmonic for each primary method. Use one common five-fold ridge readout with training-fold centering and scaling, penalty equal to the number of training cells, all available genes and no tuning. Predict arc and, separately, the pair of sine and cosine of true phase. Compare pooled squared errors with fold-specific training means. Only the readout is cross-fitted. These targets assess retained information, not the quality of the inferred order.
- For fibroblasts use log1p counts per 10,000 eligible, nonreserved transcripts in the corresponding RNA layer. Fit each peak with an intercept, log depth and a first harmonic. Use mean standardized expression of the four anchors per class for orientation. Include amplitude, angle separation, leave-one-anchor-out direction stability and the sign and magnitude of every held-out offset in radians. The direction is uncertain when either anchor signal is weak or the two peaks are nearly coincident or antipodal. No conversion to minutes or claim of velocity validation.
- For prostate use the same 19,999 stage permutations for every method and refit. Use the mean triplet agreement over refits as the statistic and the upper-tail plus-one rank. Control the family of four primary full-panel methods by Holm's procedure. Compute 1,000 within-library bootstrap readouts per draw using fixed phases. Compute pairwise rank agreement over cells common to two refits. Report endpoint contrast as the distance from intact to late castration minus that from intact to late regeneration. For linear controls also give distances between median linear percentiles as a separate diagnostic. No reconstruction is oriented with stage labels for fitting. For the example plot only, center the intact mean at zero and use the same single reversal allowed for scoring. Display the full distributions of the first draw with a von Mises kernel of concentration 8. Show all eleven stages with ordinal labels.
- Summaries use paired means and percentile intervals for synthetic draws, medians and interquartile ranges over held-out fibroblast genes, and means and resampling ranges for prostate. Report counts and the direction of each difference. Never interpret the number of triplets or subsamples as independent sample size.

## Follow-up checks prompted by the audit

Added after the first fits began, separate from all primary estimates.

- The small fibroblast panels have two barcode prefixes. Add a prefix indicator to the depth baseline and peak fits as a sensitivity. Preserve the pooled analysis. These prefixes alone do not establish biological replication.
- The previous single-process notebook used two PCs after concatenating RNA layers, while the mixed analysis used three. Add a two-PC concatenated cHunter run for both large panels to disentangle the feature representation and the number of PCs.
- The benchmark environment shares the cHunter lock. The VeloCycle wheel also pins a full notebook environment, including older numerical dependencies. Repeat the 5,000-step phase fit for the first draw of each positive simulation design, both fibroblast panels and the main regeneration panel in a separate environment with the wheel's original dependency pins. Report the paired sensitivity and software versions. These first draws illustrate software dependence without providing a second performance estimate across seeds.
- scPrisma software can return an almost uniform soft matrix with a valid hard permutation. Report the soft standard deviation and mean assigned mass multiplied by the number of cells, together with the maximum row and column sum errors. Flag scaled standard deviation below 0.001 as nearly uniform, and maximum row or column deviation above 0.1 as a large constraint violation. These descriptive thresholds never remove a fit.

## Exploratory full-size topology check

The 600-cell three-PC diameter score exceeded the nominal 5% permutation threshold in only 2 of 20 isolated circles, 0 of 20 mixtures and 1 of 20 in each negative control. After seeing these reduced results, we added a matched 3,000-cell check to determine whether the reduced design was representative. The full draws have twice as many genes per block as well as more cells, so any change cannot be attributed to cell count alone. Retain both analyses and all controls.

For every full draw check the same four conditions with 99 new independent permutations per condition, recomputing count depth, three PCs, H1 lifetimes and diameter each time. Take arc-only counts directly from the independent block of the full mixture and independently shuffle every gene of the full isolated circle for the negative control. The two additional 3,000-cell controls are only for this post hoc topology test. No tuning, alternative weighting or filtering. Preserve every null score, seed and source digest. The test assesses organization relative to disrupted gene-wise associations, which is neither a test against every open trajectory nor a random gene-set test.

## Matched scPrisma parameter check

The initial soft assignment errors motivated a second Torch sensitivity. After seeing early fits, we specified one refit of every task using the same software, seed, expression matrix, momentum, batch size and 100 steps as the tutorial run. Change only `optimize_alpha` to true. This isolates empirical spectral fitting from the effects of increasing the number of steps or switching to the NumPy implementation. Keep both arms even if a soft solution is almost uniform or violates row or column constraints. These post hoc checks are outside the primary family of stage-label tests.

## Luminal cell composition in prostate

Added on 17 December after primary fitting began, prompted by a difference between the historical luminal cohort and the L1-only protocol. The first L1 fit files were in progress and the cohort counts were known. This is a paired sensitivity within the third benchmark. The original L1 tests, their correction family, and the planned primary and diagnostic fits remain unchanged.

- Use exactly the same 22 libraries, 200-gene screen, androgen-response panels, normalization, cell counts, model seeds and blind fitting as for L1. Pool the deposited annotations Epi_Luminal_1, Epi_Luminal_2Psca and Epi_Luminal_3Foxi1. Do not add other baseline preparations or reproduce historical cell-density filtering.
- Couple each sample of 50 L1 cells to a simple random sample of 50 pooled luminal cells. Independently in each library, use a separate random stream to draw the number of replacements from a hypergeometric distribution using the eligible L2 and L3 total as successes. Uniformly choose this many of the 50 slots and replace them with a uniform sample without replacement from L2 and L3 combined. Conditional on the number replaced, thinning a uniform L1 sample is itself uniform. This keeps every shared cell in its original slot before common panel QC. Apply both panels to that same pooled draw. Report exchanges by library and any changes to detected features or rows.
- Refit the four primary methods and diffusion pseudotime for both panels and all 20 draws. Retain PC1 from the PCA fit. This adds 200 fits. Report paired changes in rank-based stage triplet fraction, angular return for circular methods and agreement over common L1 cells. To separate refitting from changes in cell composition, compare the two fits on shared cells while keeping each full sample's rank spacing fixed. Also show the pooled fit with L2 and L3 omitted after fitting. Shared-cell order agreement reranks the shared cells only. Linear orders are wrapped solely to compute triplet scores.
- These are descriptive changes and ranges across paired draws. The added comparisons have no equivalence margin and do not enter the four primary stage tests. A small mean change need not imply that subtype composition is immaterial for every stage or every method.

## Reporting both scPrisma settings

On 17 December, after seeing the first isolated and mixed 3,000-cell fitted-alpha estimates, we decided to show that sensitivity next to the original Torch tutorial fit in the opening table and to add descriptive paired contrasts against cHunter. The reason was a material change in agreement accompanied by residual soft-assignment errors. This is an exploratory reporting decision made with partial results in hand. Keep all draws, preserve the original four primary methods and flag the added row as outside the Holm family. The two alpha settings share the same Torch implementation, number of iterations and random seeds. A change in phase agreement alone does not establish convergence.

## Spacing of prostate angles

On 17 December we saw concentrated cHunter angles and a difference between rank and native return in the first three L1 fits. Both scales were already part of the L1 protocol. Before fitting any pooled cells we added a descriptive analysis using the original angle spacing for both members of the pooled comparison on both panels. Report chronology and endpoint return on both scales for each circular method. Linear controls retain only their rank-based chronology score. Rank spacing answers a question about order and can stretch a narrow occupied arc around the full circle. An angular contrast after ranking is a distance in this transformed space. Neither scale establishes physical time or repeated cycling.

## Numerical ties in descriptive counts

In a partial-table replay on 17 December, rounding intermediate values to 12 significant figures changed a sign count for simulated gene-peak agreement. The two paired differences were about −1.1 × 10⁻¹⁶ and +2.2 × 10⁻¹⁶. We now preserve round-trip precision and count paired differences of absolute size at most 10⁻¹² as numerical ties when reporting directions across simulation draws or marker genes. This convention has no effect on the estimates, intervals, stage tests or returned orders.

## Check of matrix multiplication warnings

On 17 December, after seeing the early simulation, fibroblast and prostate results, we specified a separate numerical replay because many successful cHunter and VeloCycle jobs emitted NumPy matrix multiplication warnings. The saved model outputs were finite. Finite outputs alone do not resolve a warning about an intermediate computation.

Repeat the three-PC cHunter and PCA fits for all 190 original inputs and the 40 pooled luminal inputs. Use the same feature matrices, row order, source, seeds, two-thread limit, CPython, NumPy 2.2.5 and SciPy 1.15.2. Switch from the macOS Accelerate builds to the macOS OpenBLAS builds in the same lock file. Store the alternative outputs separately. Check warning counts, agreement on ranks and original angles, angular discrepancies after one rotation and optional reversal, concentration, leading H1 lifetimes and separation of the leading two classes. Retain the full range and investigate any material change in primary readouts. This check does not replace a primary estimate, increase the number of draws or encompass other configurations. The separate VeloCycle check repeats the full phase model for the first draw of eight panels using the original dependency versions.

## Paired summaries for the stage readout

After seeing early prostate fits on 17 December we added a descriptive table of method differences on the same sampled cells. It parallels the paired simulation and marker tables. Include all six pairs among primary methods, cHunter against the linear baselines for chronology, and the two contrasts with the fitted-alpha scPrisma sensitivity. For each panel and angle scale report the distribution of paired differences and use the same 10⁻¹² tolerance for numerical ties in direction counts. No new tests or confidence intervals. The stage-label tests assess association with the intervention sequence separately for each method and cannot establish that one method is more accurate than another.

## Joint outcomes in the same simulated mixture

On 17 December, after viewing the separate averages and paired phase comparisons in the first 12 complete full-size primary mixtures, we added a descriptive check. A weak order can carry little information about either the gradient or the cycle. Averages over separate outcomes can also mask a trade-off within a draw.

For each pair among the four primary methods and the fitted-alpha scPrisma sensitivity, count draws in which one method recovers the cycle better and carries less gradient information on the **same** simulated cells. Give both directions, both types of trade-off, and any ties. Use the existing absolute tolerance of 10⁻¹² for either difference. Evaluate circular rank agreement with gradient prediction gain, original angle agreement with original angle gain, and rank agreement with distance correlation. Include both sizes of mixture. Keep the effect sizes, draws and primary tests unchanged. The counts are post hoc, give each draw equal weight, and do not distinguish small from large differences.

## Reading the 3D examples

The four pages pair the two geometries for each input. The isolated and mixed simulations share cells, phase and 300 cyclic genes. The mixture adds another 300 independent gradient genes. A second RNA layer supplies another observation of each gene. The 40-gene switch follows a different generative model. The original 600-cell and 3,000-cell comparisons also change the gene count and observed depth. None of these comparisons identifies a minimum gene count. A crossed panel analysis across 20 draws was proposed, then set aside before fitting. The one-draw comparison below holds cell number fixed.

On 17 December we added an exploratory comparison confined to the first isolated cycle (draw 19001, 3,000 cells, 300 spliced genes). We looked at the resistance results before choosing to try smoothing and trimming, and then at diffusion map coordinates. We considered the expression graph before trying a graph on the first three PC scores. We retained every version. These plots are separate from the benchmark. No method or setting in the original comparison changes.

### Coordinates, colors and smoothing

For the graph embeddings, connect each observation to its ten nearest neighbors and symmetrize by the union of those edges. All edge weights are one. Write $D$ for the degree matrix and $A$ for the adjacency matrix. For each of the first three nonconstant eigenpairs $(\mu,u)$ of $I-D^{-1/2} A D^{-1/2}$, use one of the following coordinates.

- **Diffusion map at time one** uses $(1-\mu)D^{-1/2}u$. The random walk is $D^{-1} A$. The RNA graph starts from the log-normalized expression matrix. The PC graph starts from its first three unscaled PC scores. Both yield three new coordinates.
- **Corrected resistance** uses $(1-\mu)D^{-1/2}u/\sqrt{\mu}$ on the RNA graph. The squared Euclidean distances approximate corrected resistance with three retained modes. See [Damrich et al., Proposition 6.1](https://arxiv.org/pdf/2311.03087#page=5). cHunter uses Euclidean distances in these coordinates.

In a separate smoothing illustration, move each resistance point halfway to its row-normalized Gaussian-weighted mean over ten other points in the resistance embedding. Use the distance to neighbor ten as the Gaussian standard deviation. The density filter separately retains the 90% of original points with the smallest such radius. The other methods keep their full-data fits. When comparing with the density filter in the viewer, restrict both predictions and truth to the retained 2,700 rows before aligning and scoring.

Each fit selects the longest H¹ bar with coefficients modulo three and uses its midpoint for the cHunter calculation. Calling the package with three coordinates uses its fixed parameter of 0.2. Its heat kernel uses squared distance in the exponent and a bandwidth proportional to mean nonzero edge distance. Rescaling all coordinates can therefore alter the weights and fitted angles. The results reflect this implementation, including scale.

For display and scoring, choose a single rotation and possible reversal using simulated phase after fitting. Native and rank displays align independently. The 90% width is the shortest arc containing at least 90% of fitted angles before ranking. The longest to next-longest lifetime ratio measures relative separation of two features. A hole visible in projection or a high ratio does not identify the simulated process.

| First isolated draw | Fitted cells | Original agreement | Rank agreement | 90% width | Longest / next H¹ lifetime |
|---|---:|---:|---:|---:|---:|
| cHunter on three PCs | 3,000 | 0.831 | 0.829 | 298.52° | 1.23 |
| Diffusion map from those PCs | 3,000 | 0.887 | 0.893 | 303.41° | 1.87 |
| Resistance from RNA | 3,000 | 0.006 | 0.668 | 0.43° | 1.04 |
| Diffusion map from RNA | 3,000 | 0.012 | 0.604 | 1.37° | 1.04 |
| Smoothed resistance | 3,000 | 0.014 | 0.650 | 2.08° | 1.14 |
| Filtered resistance | 2,700 | 0.014 | 0.587 | 2.93° | 1.04 |

On the retained cells, the original resistance fit gave 0.007 native and 0.666 rank agreement. The PC-based diffusion map performed best among these six cHunter fits on this one example. No inference across draws or datasets follows from this comparison. The illustration uses the same macOS numerical environment described above. A direct check of the PC diffusion graph yielded 18,364 undirected edges and random-walk eigenfunction residual below $10^{-12}$. The graph is reconstructed from the archived PC scores independently of the color labels.

The [individual arrays](figures/embedding) preserve each 3D position, raw fitted angle in radians, retained row or row index, and simulated phase. The original PCA fit lifetimes are also in the main prediction archive. Small differences in eigensolver direction or angles can occur on a new machine. Figure generation uses the stored values at full precision. Only the offline display payload rounds positions and angles.

### Reducing the number of cyclic genes

After viewing the diffusion results at 300 genes we used the same 3,000 cells and the first 150 genes of their existing random column order. These are the genes from the original 600-cell control. We recomputed total counts per cell, log normalization, three PCs and the ten-neighbor graph in that PC space. The median depth fell from 1,017 to 562.5 counts.

| Draw 19001, 150 genes | Original agreement | Rank agreement | 90% width | Longest / next H¹ lifetime |
|---|---:|---:|---:|---:|
| cHunter on three PCs | 0.020 | 0.487 | 8.47° | 1.10 |
| Diffusion map from those PCs | 0.425 | 0.510 | 221.23° | 1.16 |

Diffusion widened the occupied arc. Agreement in ordering changed by only 0.023, and remained well below 0.893 for diffusion on the full panel. The result applies to this draw and nested subset. Panel composition and total depth changed together. The [array archive](figures/embedding/half_panel.npz) includes the selected genes, source rows, depths, original and diffusion coordinates, phases and ordered lifetimes.

### Matched polar angles on the isolated and mixed examples

After inspecting the diffusion coordinates, we scored the polar direction in the first two coordinates of each embedding using `atan2(y, x)` at its original origin. The third coordinate enters the cHunter fit but is omitted from the projected angle. We made no adjustment to the center or relative axis scales. This comparison therefore changes both the dimension used for phase estimation and the estimator. It cannot isolate the effect of cohomology.

We then applied the same comparison to the matched mixed example. For the smaller mixed panel we selected exactly the 150 cyclic genes and 150 independent gradient genes of the reduced control, in its existing order. We verified the first 600 rows against the control and fitted all 3,000 rows. This keeps the same cyclic genes, cell identities, phase and gradient across the paired panel comparisons. Within each panel the two estimators use identical coordinates in the common dimensions. We recompute the total, log normalization, PCA and diffusion graph after changing the gene set.

| Mixed genes per process | Angle estimator | Rank agreement | Gradient gain on ranks |
|---|---|---:|---:|
| 150 | PC1–PC2 polar | 0.726 | 9.6% |
| 150 | cHunter in PC1–3 | 0.547 | 11.7% |
| 150 | D1–D2 polar | 0.669 | 20.7% |
| 150 | cHunter in D1–3 | 0.577 | 24.8% |
| 300 | PC1–PC2 polar | 0.737 | 32.3% |
| 300 | cHunter in PC1–3 | 0.837 | 0.4% |
| 300 | D1–D2 polar | 0.821 | 16.8% |
| 300 | cHunter in D1–3 | 0.894 | 0.2% |

Higher agreement favors phase recovery. Lower gradient gain indicates less prediction of the independent gradient with one harmonic. It cannot demonstrate independence. The best joint result changed between the two selected panels. In the isolated examples the D1–D2 angle agreed with the true order at 0.755 for 150 genes and 0.901 for 300. The corresponding PC1–PC2 values were 0.757 and 0.903. These are descriptive observations within draw 19001. A change selected after inspecting outcomes requires independent evaluation.

The [isolated](figures/embedding/projection.csv) and [mixed tables](figures/embedding/mixed_projection.csv) include both angle spacings. `pca` means the ordinary PC scores, and `pcmap` means a time-one diffusion map computed on the PC1–3 graph. `polar` denotes the two-axis angle in that space. Arrays are in `projection.npz`, `mixed_projection.npz` and `mixed_half.npz`. All fits for these illustrations use the spliced layer. The mixed half-panel export first failed a numeric check on string gene names after scoring. We validated strings separately and reran the unchanged estimators. Every printed score matched the first attempt.

## Androgen response in three dimensions

After viewing the synthetic examples and the prostate scores we made a [rotatable comparison](output/androgen.html) and [PDF](output/pdf/androgen.pdf) for L1 draw 49001. The main panel retains 94 genes in this draw. The second panel uses the 29-gene selection. Both use the same cells, counts per gene, whole-transcriptome depths and sampling. The three PCs explain 30.2% and 48.3% of the log-normalized expression variance in the two panels. The reference PCA scores and polar angles are checked before constructing the new graph.

We use the same time-one diffusion map on unscaled PC1–3 as for the synthetic example. The symmetric 10-neighbor graphs have 6,958 and 6,967 edges. Both are connected. The same camera rotates both panels. We preserve the relative scale of the three axes within each plot. Eigenvector signs are independent between inputs. Stage labels are applied after constructing the coordinates. A visible gap in one projection cannot establish a topological cycle or a change in ordering accuracy.

The public `figures/embedding/androgen.npz` and `androgen_29.npz` files contain `pca`, `diffusion`, `stage`, `library`, `id_hash` and `genes`. The adjacent JSON files give the task keys and input hashes. The original cHunter estimates use three PC scores directly. Diffusion pseudotime is a separate linear control that uses ten PCs and 30 neighbors. None of these exploratory displays change the estimates or the choice of genes.
