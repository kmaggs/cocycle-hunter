# Regeneration day and the cHunter cell-cycle coordinate

![Cell-cycle coordinate by regeneration day with S and G2/M expression](day.png)

Day 1 shows a group with higher S-phase marker expression. Day 2 has the smallest share of cells near the dense baseline cluster and many cells in the regions with high S and G2/M expression. Day 3 shows both a cluster near baseline and cells across the rest of the loop. By day 7 most cells fall near baseline again. Castration day 28 is the pre-regeneration reference. Each sample contains different cells.

## Reading the figures

Each dot is a cell. Horizontal position is the fitted circular coordinate, with 0 and 1 joined. Its origin and direction are arbitrary. Vertical jitter is for visibility. We selected the shaded interval from 0.05 inclusive to 0.15 exclusive by eye after seeing the cluster. The percentage is the number of cells inside it divided by the number sampled at that stage. A fitted coordinate can assign many cells with low marker expression to a narrow interval. These percentages cannot establish quiescence, cycling fractions or phase durations.

Colour shows the mean expression of 17 S-phase markers minus the mean of 26 G2/M markers per cell. Values saturate at ±0.25, with blue for higher S and orange for higher G2/M. Expression is log(1 + counts normalized to 10,000 per cell) before smoothing. The lower panel averages each marker set separately over all cells in each of 20 equal intervals of width 0.05. It connects the first and last bins across the wrap. All 43 markers were excluded from the three fitted gene panels. They can be correlated with the fitted genes and provide biological context, without measuring the true phase of each cell.

![Distributions of each library, normalized separately](libraries.png)

Each bar uses the size of its own library as denominator. Both libraries show the day-2 dip in the shaded interval and a return toward baseline on day 7. The day-7 percentages differ by 12.3 percentage points before rounding. Library numbers distinguish samples within a stage. All ten samples share one coordinate fit.

## Analysis and data

We used the [early-window geometry](../README.md) for the 48 genes in the small VeloCycle set that passed the early-window variability filter. The 6,065 luminal cells are the complete early cohort. We used the first three PCs of log expression before MAGIC, followed by six local PCA smoothing steps with 606 neighbours. The window determined which cells entered the analysis. After that, the coordinate fit used neither stage labels nor the held-out marker values.

We computed the longest-lived first cohomology class over the field of three elements and verified the saved persistence intervals. Only one class survives at its lifetime midpoint. At this distance all cells connect to the loop. We used cHunter’s weighted least squares with three input dimensions and alpha 0.2, then reduced the solution modulo one. The coordinate winds once around the verified representative loop. The present analysis describes how the distribution differs by sampling day. It does not test statistical significance across days.

- [Cells](cells.csv) uses zero-based row numbers in [geometry.npz](../geometry.npz). The `bin` column starts at zero. The `in_band` flag marks the shaded interval.
- [Stage and library counts](by_day.csv) includes denominators and unrounded percentages. Pooled counts include both libraries.
- [Marker profiles](marker_profile.csv) includes bin centres, cell counts and the two means.
- [Fit](Small.npz) stores the coordinate, unwrapped solution, connected-cell mask, cocycle, distance threshold and winding number.

To redraw the plots and run the checks from the repository root, use the saved fit in the benchmark environment.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.regen_day_plot
python -m pytest -q benchmarks/enrichment/test_regen_coordinate.py
```

To refit from the saved smoothed coordinates, run `python -m benchmarks.enrichment.regen_coordinate Small` before redrawing. The fit requires a C++17 compiler and substantially more memory than the plots.
