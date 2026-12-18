# Synthetic alignment on matched 150-gene panels

We compared the stored PCA, cHunter, VeloCycle and scPrisma estimates to the preprocessing pilot on the same 600 cells and 150 genes per programme. The mixture adds 150 independent gradient genes to the 150 cyclic genes. Every positive panel is scored, regardless of the ring-test outcome. The new settings were explored on these simulations or their parent draws. Treat the comparison as descriptive.

## What the local PCA step does

We adjust the counts for depth and gene variability, then keep three principal components. For each cell, estimate the leading direction of variance among its 60 nearest other cells. Compute the vector towards their Gaussian-weighted mean. Remove the component parallel to that local direction, then move halfway along the remaining vector. Update all cells simultaneously. Refit neighbours and directions on each of six passes. This aims to reduce scatter across a curve while limiting movement along it. cHunter then estimates phase from the longest-lived loop. [Implementation](../../../pilot150/local.py)

## Same 19 draws for each row

Order is agreement of circular ranks with true phase allowing a global rotation and reversal. Raw agreement also scores the original angular spacing. Both range from 0 to 1, where 1 is perfect. Leakage is the percentage reduction in five-fold squared prediction error for the unrelated gradient after adding one sine and cosine of ranked phase to an intercept. Lower leakage is preferable when phase recovery is good.

| Pipeline | Isolated order | Mixed order | Isolated raw | Mixed raw | Mixed leakage |
|---|---:|---:|---:|---:|---:|
| Original cHunter | 0.365 | 0.345 | 0.094 | 0.096 | 12.3% |
| Original PC1–2 angle | 0.669 | 0.483 | 0.670 | 0.486 | 23.8% |
| VeloCycle | 0.708 | 0.507 | 0.710 | 0.511 | 28.3% |
| scPrisma, main | 0.389 | 0.451 | 0.388 | 0.451 | 13.5% |
| scPrisma, 300 steps and fitted α | 0.634 | 0.462 | 0.635 | 0.462 | 18.7% |
| scPrisma, NumPy and fitted α | 0.603 | 0.266 | 0.603 | 0.267 | 4.7% |
| Adjusted PC1–2 angle | 0.900 | 0.623 | 0.901 | 0.627 | 46.9% |
| Adjusted PC pair chosen by radius | 0.900 | 0.709 | 0.901 | 0.712 | 30.6% |
| Adjusted counts + cHunter | 0.698 | 0.593 | 0.265 | 0.333 | 20.7% |
| Adjusted + ordinary mean + cHunter | 0.884 | 0.742 | 0.720 | 0.618 | 12.7% |
| Adjusted + diffusion + cHunter | 0.859 | 0.729 | 0.764 | 0.619 | 17.9% |
| Adjusted + local PCA, 30 neighbours and 3 passes + cHunter | 0.845 | 0.769 | 0.750 | 0.670 | 12.7% |
| **Adjusted + local PCA, 60 neighbours and 6 passes + cHunter** | 0.887 | 0.780 | 0.869 | 0.696 | 10.8% |

Compared with VeloCycle, the six-pass cHunter pipeline recovered order more closely on 19/19 isolated cycles and 18/19 mixtures. On mixtures, it improved average order agreement by 0.273. The paired 95% bootstrap interval was 0.204 to 0.338. Against main scPrisma, the mixed gain was 0.329, with an interval from 0.260 to 0.394. These intervals describe variation across draws and do not account for choosing preprocessing after looking at earlier results. The adjusted PC angle is particularly strong on the isolated cycles. On mixtures, choosing the PC pair by radius improves order recovery relative to always using PC1–2 and gives slightly higher raw agreement than the six-pass cHunter pipeline.

The original methods retain their own preprocessing. This comparison measures complete pipelines. It does not isolate an effect of the topology solver alone. The adjusted angle uses the same residuals as the adjusted cHunter pipelines. The radius rule chooses among planes 1–2, 1–3 and 2–3 by minimizing the standard deviation of distance from the origin divided by its mean, without using phase labels. The 100 fresh simulations and the 3,000-cell follow-up had no matching archived comparator runs.

## Reuse

- [Means](means.csv) and [paired differences](paired.csv) use three subsets. `primary19` uses 19001–19019. Both main scPrisma and its 300-step variant lack draw 19020. `complete20` retains all 20 draws for methods with complete data. `alpha13` uses 19001–19012 and 19018, the draws with separate Torch 100-step fitted-α results. Each contrast subtracts the reference from the six-pass pipeline. Intervals are the 2.5th and 97.5th percentiles of 10,000 bootstrap means resampling paired draw differences. Differences within 10⁻¹² of zero count as ties.
- [Per-draw scores](by_draw.csv) follow the [original metric definitions](../../../TABLES.md) and [pilot method names](../../../pilot150/TABLES.md). Prefixes `12_` and `radius_` denote polar angles from the first two axes and the radius-selected pair. `axes` gives the projection used. The isolated gradient values measure incidental association with labels for a programme absent from that panel.
- [Saved angles](angles.npz) contain arrays keyed by `{panel}_{draw}__fit__{method}`, alongside `__phase`, `__arc`, `__folds` and `__ids` for the simulated reference. [Source checksums](source.json) identify the original fit archives and inputs. No competitor was retrained. Run `python -m benchmarks.pilot150.alignment` from the repository root in the [pilot environment](../../../pilot150/README.md) to recalculate the tables. The optional `--extract` flag requires the original local fit archives and rebuilds the angle file.
