# Two or three PCs for androgen response?

Across three balanced 1,100-cell draws the median ring score increased with PC1–2 for both expression transforms. The first draw's score fell with two PCs for both transforms. Single-log stage order improved in all three draws.

| Input | PCs | Ring before smoothing | Ring after smoothing | Stage order after smoothing |
|---|---|---:|---:|---:|
| Single log | 1–3 | 0.005 | 0.102 | 73.9% |
| Single log | 1–2 | 0.003 | 0.117 | 83.6% |
| Archived two-step | 1–3 | 0.010 | 0.310 | 84.8% |
| Archived two-step | 1–2 | 0.025 | 0.361 | 84.8% |

Each entry is a median. We took the first two centred PCs **before** local smoothing from the [paired 93-gene fits](../single-log/README.md), keeping all 11 stages and 50 cells per library. We refit six local PCA half-steps with 110 neighbours in the plane and recomputed persistence and weighted coordinates. No MAGIC or matched-control fits were used. The existing k = 3 kernel prefactor is a global constant in the weighted solve. The [ring score](../../../pilot150/TABLES.md#ring-score-and-decisions) measures loop prominence relative to the diameter and other loops. Stage order measures the share of the 165 triples of circular stage means in chronological order, allowing one global reversal. This check cannot establish enrichment.

![Two-dimensional smoothed clouds and persistence diagrams for all six fits](two-pcs.png)

[Per-draw measurements](scores.csv) include support and angular distances in degrees to intact on castration and regeneration day 28. [Geometry](geometry.npz) includes the new clouds, persistence diagrams, paths, cocycles and phases. Reproduce from the saved three-PC results using the pilot environment and `python -m benchmarks.enrichment.androgen_two_pcs` at the repository root. Add `--plot-only` to redraw.
