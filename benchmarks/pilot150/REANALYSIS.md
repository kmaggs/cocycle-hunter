# Reuse the simulations without fitting the models

This local bundle contains only the simulation study. Each simulation has paired conditions, so the draw is the unit of replication. The expression matrices, coordinate arrays, phases, scores, interval endpoints and labels are saved. Fit data are kept in the original row order. The published CSVs retain full precision. Browser coordinates are only for display.

Copy `reader.py` from this archive next to the ZIP, or import it from the repository as `from benchmarks.pilot150.reader import Pilot`. Use Python 3.10+ with NumPy. The reader uses the ZIP directly and does not require the benchmark environment.

```python
import numpy as np
from reader import Pilot

with Pilot("pilot150-reanalysis.zip") as pilot:
    print(pilot.verify())  # SHA-256 of every payload
    print(pilot.table("ring_summary")[:2])
    fit = pilot.small(22001, "mixed")  # 600 cells, adjusted local PCA
    original = pilot.small(22001, "mixed", "base")
    np.testing.assert_array_equal(fit["ids"], original["ids"])
    np.testing.assert_array_equal(fit["counts"], original["counts"])
    print(fit["counts"].shape, fit["p"])
    observed = pilot.diagram(fit)  # two columns, birth and death
    first_shuffle = pilot.diagram(fit, 1)
    print(fit["scores"][0], np.median(fit["scores"][1:]))
    # Raw angle agreement. The maximum allows a global reversal.
    difference = fit["phase"] - fit["true"].astype(float)
    reverse = fit["phase"] + fit["true"].astype(float)
    print(max(abs(np.mean(np.exp(1j * a))) for a in (difference, reverse)))
    full = pilot.large(21102, "mixed")  # 3,000 cells, local PCA
    print(full["xyz"].shape, full["h1"].shape)
    diffuse = pilot.permutations(21102, "mixed")
    print(pilot.diagram(diffuse, 99).shape)
```

## Keys and families

- Independent 600-cell draws use seeds 22001–22100. The panels are `shuffle`, `arc`, `gradient_noise`, `cycle` and `mixed`. The 150-gene cycle and gradient panels are combined in random column order for the 300-gene mixture. The `gradient_noise` control keeps the gradient and shuffles the cycle component. Never treat shuffled cells as having true cyclic labels.
- The 600-cell methods are `base`, `gene_robustnb`, `gene_robustnb_mean_60_6`, `gene_robustnb_normal_60_6` and `gene_robustnb_diff_binary_20_8_24`. The main comparison uses the first and fourth. The polar angle of a stored cloud is `np.arctan2(xyz[:, 1], xyz[:, 0])`.
- Independent 3,000-cell evaluation draws use seeds 21101–21120. Use `cycle`, `mixed`, `arc` or `shuffle` with `large`. Look up available method names in `tables/fits_3000.csv`. Rows for a derived polar angle on an already fitted cloud use the same cloud as the method after the `polar_` prefix. The saved angles in the cHunter archives are the original, unaligned estimates in radians, including cells with no neighbours at the selected scale.
- The 3,000-cell calibration negatives use seeds 21001–21039. Their thresholds use other simulations, separately for each method and width. A calibrated call is distinct from the within-draw shuffle p-value.
- Exploratory draw 19001 and 19 internal follow-ups 19002–19020 use the same parent simulations as the original 600-cell table. The complete original simulated counts are under `inputs`. The small panel keys are `circle_small`, `mixed_small`, `arc` and `shuffle`. The first 150 selected cycle genes in the 3,000-cell run equal the genes used in the smaller subset. The 3,000-cell shuffled control permutes all rows independently of the old 600-cell shuffle.

## Files

- `tables/ring_by_draw.csv` and `tables/phase_by_draw.csv` use split, seed, panel and method. Do not pool splits. The long list of draw-wise permutation vectors is in `tables/permutation_scores.csv.gz`. The exact test uses `(1 + sum(scores[1:] >= scores[0])) / 100`. Rounding the scores before this calculation can change ties.
- `pilot150/fresh` holds the 100 new reduced panels and their original row IDs. The 600-cell permutation outputs are in `pilot150/confirmation`, followed by the observed positive-panel fits in `pilot150/confirmation_phases`. The original 600-cell comparison is in `pilot150/permutation`. Each permutation archive records the observed cloud, the seed or stream, 100 diameter-normalized scores, the 100 diameters and a concatenated H1 array. The diagram for index i is `h1[offsets[i]:offsets[i + 1]]`. Index zero is observed. Shuffled point clouds can be rebuilt from the recorded streams and raw counts with the benchmark code.
- `pilot150/independent` and `pilot150/labels` contain the new 3,000-cell counts and target values. `pilot150/replication` contains the independent diffusion permutation records and the two 300-gene calibration controls with one observed diagram each. `pilot150/fits` holds the 3,000-cell cHunter and direct-angle estimates. Within a cHunter archive, `support[i]` is the size of the connected component containing cell i at the longest interval midpoint. Disconnected components have no common phase origin. `phase` always refers to an angle, even when ring detection has failed.
- `protocols` describes the order of the analyses and defines every reported statistic. `manifest.json` records every payload's SHA-256. Files under `fits` and `nulls` without a `pilot150` prefix are the prior 600-cell reference archives. All original simulation expression files are synthetic. No patient, animal or cultured-cell data are included.
