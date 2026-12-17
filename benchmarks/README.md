# Comparing cyclic orderings

This directory contains evaluation functions and a proposed protocol for the [synthetic](../examples/Synthetic) and [cycling fibroblast](../examples/Capolupo) examples. It does not fit models. Run the tests from the repository root with `uv run --locked --dev python -m pytest -q benchmarks`.

## What to compare

Use cHunter, the PC1–PC2 angle, [VeloCycle manifold learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC11621032/) and [scPrisma cyclic reconstruction](https://pmc.ncbi.nlm.nih.gov/articles/PMC10635821/). All four give an ordering. A fitted ordering alone cannot establish that a cycle exists. Evaluate evidence for a cycle and estimates of RNA velocity separately.

1. **Recover an isolated cycle.** Generate 20 independent draws of 3,000 cells and 300 genes with the [Lederer simulator](../examples/Synthetic/lederer_utils.py). Score cyclic order against the simulated phase. Include a second generator using the recurrent transcription model and negative binomial observations. Define phase from complete post-transient cycles of the noiseless trajectory, independently of the inferred order.
2. **Separate a cycle from an independent gradient.** Use 300 cyclic and 300 arc genes per draw. Randomly pair rows of the two blocks, shuffle the final rows and columns, and hide the process labels. Save both latent variables outside the fitting object. Run the full mixture and give every method the same cyclic-only panel as a positive control. Score both recovery of the cycle and residual prediction of the arc. Include an arc alone and independently shuffled genes as negative controls.
3. **Recover held-out expression in cycling fibroblasts.** Use the [Capolupo counts distributed with VeloCycle](https://zenodo.org/records/12517650). Split distinct markers into five fixed folds balanced across S and G2/M. Infer order from four folds and score the remaining markers on their original, unenhanced expression. Repeat through all folds. Keep a separate set of orientation markers for any directional readout. Record cell and gene retention at each step.

## Common inputs and method-specific settings

- Match cell IDs, gene IDs, random draws and validation folds. Use spliced counts alone for the main comparison where available. Give count models integers and expression methods their prescribed transformations. Keep concatenated spliced and unspliced features, smoothing, density selection and alternative gene panels in separate sensitivity analyses. Never supply identical copies of one layer as a measured pair.
- Keep the existing 200-step VeloCycle fit as a replication check. Compare it with the paper's typical 5,000 manifold steps, recording loss and convergence. Its [preprocessing helper](https://github.com/lamanno-epfl/velocycle/blob/412716b0cb42bd22dd4e1e8b23b2cacde30a7d98/velocycle/preprocessing.py) accesses both layers. The standard [phase likelihood](https://github.com/lamanno-epfl/velocycle/blob/412716b0cb42bd22dd4e1e8b23b2cacde30a7d98/velocycle/phase_inference_model.py) uses spliced counts. Validate any single-matrix adaptation against the paired implementation and label it explicitly.
- Start with de novo [scPrisma reconstruction](https://github.com/nitzanlab/scPrisma/blob/b7bc40b7277654b917f0dae45f65935fdd3328d4/scPrisma/algorithms.py). Also evaluate its ability to remove a recovered cycle while preserving an independent gradient. Measure the gradient in the residual matrix separately from leakage into the first ordering. Exclude validation genes from feature selection, reconstruction and enhancement.
- Lock preprocessing and settings on separate pilot seeds. Run all methods on the same subsets if memory limits require downsampling. Save failures, coverage, runtime, peak memory, versions and seeds. Summarize paired differences across simulations. On real data, distinguish sensitivity to resampling from variation between biological replicates.

## Scoring conventions

Align by stable cell ID first. A cHunter coordinate in turns becomes radians by multiplication by `2 * np.pi`. Use VeloCycle's raw phase in radians. For scPrisma use the rounded permutation, where each row specifies the input cell at that position in the new ordering. The inverse permutation gives the position of each original cell.

```python
import numpy as np
from benchmarks.phase_metrics import circular_agreement, harmonic_gain, order_to_phase, rank_phase

# Example with a known permutation and a known, arbitrarily rotated reference.
order = np.array([2, 0, 3, 1])
phase = order_to_phase(order)
reference = np.array([1, 3, 0, 2]) * np.pi / 2 + 0.3
assert np.isclose(circular_agreement(phase, reference), 1)
```

- `circular_agreement(phase, truth)` compares circular ranks up to rotation and reversal. It measures order without assuming equal time intervals between adjacent cells. Use `ranks=False` as a secondary measure of native angular spacing. Never use the evaluation alignment to set the direction for biological validation.
- `harmonic_gain(rank_phase(phase), target, folds, covariates=X)` fits a sine and cosine in addition to a baseline of an intercept and optional covariates. The score is one minus the ratio of pooled test squared errors for the augmented and baseline models. Higher values indicate stronger prediction. For a held-out marker this is desirable. For an independent nuisance gradient a large positive value indicates leakage. Check nonlinear dependence separately. The folds cross-fit the regression only. Hold genes out before fitting phase.
- Preserve negative gains. Record missing or degenerate fits as separate outcomes. No numerical score should be imputed for a method that lacks a corresponding output.
