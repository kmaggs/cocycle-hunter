# Reanalysis and reproduction

[Results](README.md) · [Definitions](METHODS.md) · [Source hashes and software versions](inputs.json)

The branch contains the derived outputs needed to inspect or rescore the analysis. It excludes raw count and expression matrices. The interactive page is a scientific figure and uses rounded coordinates only for display. Use the arrays below for analysis.

## Open a primary fit

From the repository root in the benchmark environment, this example reads the first early E2F draw. Pathway indices and cell indices are zero-based. The nominal seeds start at 49001.

```python
from pathlib import Path
import numpy as np
import pandas as pd

folder = Path("benchmarks/enrichment/hallmark")
screen = folder / "screen"
design = np.load(folder / "design.npz")
panel = list(design["terms"]).index("E2F Targets")
key = f"primary_49001_{panel:02}"
cells = design["early"][0]
stage = design["stage"][cells]
genes = design["names"][design["available"][panel] & design["single_early"]]
with np.load(screen / "main-early-geometry.npz") as points:
    pcs = points[key + "_pc"]
    smoothed = points[key + "_x"]
with np.load(screen / "main-early-diagrams.npz") as diagrams:
    before = diagrams[key + "_raw_h"].astype(float)
    after = diagrams[key + "_h"].astype(float)
with np.load(screen / "biology/main.npz") as fit:
    phase = fit[key + "_phase"]
    supported = fit[key + "_support"]
    trace = fit[key + "_trace"]

scores = pd.read_csv(screen / "scores.csv.gz", float_precision="round_trip")
row = scores.query("recipe == 'primary' and window == 'early' and seed == 49001 and panel == @panel").iloc[0]
life = np.sort(after[:, 1] - after[:, 0])[::-1]
contrast = life[0] - np.sum(np.ldexp(life[1:], -np.arange(1, len(life))))
assert np.isclose(contrast / (row.diameter * np.sqrt(3) / 2), row.ring)
assert (len(cells), len(genes)) == (1100, 58)
```

- [design.npz](design.npz) holds pooled stage, library and subtype codes, the two draw matrices, the full early indices in `early_rows`, archive row crosswalk, per-cell depth, mapped gene masks, unambiguous feature masks and HVG lists. `all` and `early` are ten-by-1,100 matrices of positions in the pooled population sorted by sample ID. Stage labels are defined in [Methods](METHODS.md). The primary fits never use treatment labels in the score.
- [screen/scores.csv.gz](screen/scores.csv.gz) holds 9,100 post-smoothing fits. For pre-smoothing use [diagnostics/before-draws.csv](diagnostics/before-draws.csv) with the same key. [screen/rankings.csv](screen/rankings.csv) has 1,000 summary rows. [diagnostics/genes.csv.gz](diagnostics/genes.csv.gz) lists genes in fitted column order. The exact ordering of the earlier transfer pilot panels is preserved in [pilot/panels.npz](pilot/panels.npz).
- Each diagram file uses `{recipe}_{seed}_{panel:02}_h`. Columns are birth and death. Cast the float32 interval endpoints to float64 **before** subtracting. For the primary pre-smoothing diagrams append `_raw_h` instead of `_h`. The post02 arrays ending in `_ids` contain retained positions in that draw. Other settings keep all input positions. Use `main-{window}-diagrams.npz` for primary, pc2, pc5 and post02, `other-{window}-diagrams.npz` for renorm, second, second_hvg, cross and detected. Use `full-early-diagrams.npz` and seed 0 for full and full_second.
- Geometry files use the same keys with `_pc` or `_x`. The branch retains both point clouds on all 1,000 primary fits, the 100 full early fits and the first draw for each focal alternative. Files follow the diagram convention, except for `full-geometry.npz` and `full_second-geometry.npz`. The first-draw secondary raw diagrams use `diagnostics/first-draw-raw.npz` with window prepended to the key. Every fitted cloud is also saved locally under `benchmarks/.run/androgen_check/hallmark/fits` in this checkout. The [manifest](screen/manifest.json) records hashes for the screen exports.
- [screen/biology](screen/biology/) holds phase summaries, per-stage results and individual coordinates. `main` covers the four focal settings and four biological examples. `other` covers all-stage androgen in the five other balanced alternatives. The same key plus `_rows` gives pooled row indices, `_phase` gives turns in [0, 1) or NaN outside support, `_trace` indexes positions in the retained fit, and `_signals` gives the S and G2/M means when present. The paired markers file uses separate lists defined by `s_cols` and `g2m_cols`. Failed verifications have a status row without coordinates.
- [pilot](pilot/) has one table for each phase of the pilot. Within `{step}-fits.npz`, use keys such as `cycle_24101_d3_none_h`, suffix `_drop` for omitted indices and `_phase` or `_trace` for verified solutions. Synthetic true phase is in radians in `cycle_24101_truth`. For the first draw, [examples.npz](pilot/examples.npz) stores the PC bases and pre-trim or untrimmed smoothed clouds. Remove the corresponding dropped indices from `_none_x` to reproduce a post-smoothing filter.
- [historical](historical/) has global retained rows and column indices in `{recipe}_design.npz`, then `p{panel:02}_pc`, `_ix` (retained indices relative to those global rows) and `_h` in the matching archive. For crossed results use `{input}_{panel:02}` and the global rows of the `masks` recipe. The paper scores use the distinct formula in [Methods](METHODS.md#historical-replay).

## Reproduce with the public counts

Use the [benchmark environment instructions](../../pilot150/README.md) for Python 3.10.17, OpenBLAS and a C++17 compiler. The tests use the branch outputs without the private archives. The public replay streams the original count and annotation files independently of the full preparation script and reuses the committed pathway/HVG definitions. All 1,000 public fits reproduced the saved interval counts, diameters and ring scores exactly in this environment.

```bash
source benchmarks/pilot150/env.sh
python -m pytest -q benchmarks/enrichment/hallmark
python -m benchmarks.acquire --only prostate
python -m benchmarks.enrichment.hallmark.public_replay --workers 4
```

Recreate the seven PNGs and the companion data for [explore.html](figures/explore.html) with these two commands. Keep the page and `cloud-data.js` together. No server or live connection is needed.

```bash
python -m benchmarks.enrichment.hallmark.figures
python -m benchmarks.enrichment.hallmark.viewer
```

## Full development and archive workflow

The four user-supplied historical sources are the original Hallmark 2020 GMT, human-to-mouse map, pre-MAGIC luminal H5AD and the March MAGIC H5AD. Set `GMT`, `ORTHO`, `LUM` and `LEGACY` to their respective paths. The original source hashes are checked before loading, including the serialized orthology map. The archived layer is needed for the two-step comparisons and the historical engine. The first three pilot commands work without those archives. Run from the repository root after acquiring the prostate data.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.hallmark.pilot generate
python -m benchmarks.enrichment.hallmark.pilot develop --workers 5
python -m benchmarks.enrichment.hallmark.pilot check --workers 4
python -m benchmarks.enrichment.hallmark.prepare --gmt "$GMT" --orthologs "$ORTHO" --archive "$LUM" --legacy "$LEGACY"
python -m benchmarks.enrichment.hallmark.pilot transfer --workers 5
python -m benchmarks.enrichment.hallmark.screen main --workers 5
python -m benchmarks.enrichment.hallmark.screen other --workers 5
python -m benchmarks.enrichment.hallmark.screen full --workers 2
python -m benchmarks.enrichment.hallmark.export main
python -m benchmarks.enrichment.hallmark.export other
python -m benchmarks.enrichment.hallmark.export full
python -m benchmarks.enrichment.hallmark.export summarize
python -m benchmarks.enrichment.hallmark.biology main
python -m benchmarks.enrichment.hallmark.biology other
python -m benchmarks.enrichment.hallmark.historical --legacy "$LEGACY"
python -m benchmarks.enrichment.hallmark.crossed --legacy "$LEGACY"
python -m benchmarks.enrichment.hallmark.markers
python -m benchmarks.enrichment.hallmark.additional
python -m benchmarks.enrichment.hallmark.figures
python -m benchmarks.enrichment.hallmark.viewer
python -m pytest -q benchmarks/enrichment
```

The ignored working folder holds raw intermediates and cached fits. Cache keys include input and source digests. If changing an algorithm, set a fresh `CHUNTER_WORK` directory before acquisition to avoid mixing fits. Reanalysis of archived arrays does not require recalculating the geometry.
