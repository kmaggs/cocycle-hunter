# Recompute scores from the saved orders

Open [reanalysis.ipynb](reanalysis.ipynb) with a Python kernel in the benchmark directory or the extracted reanalysis folder. It reads the files beside it. Only NumPy and pandas are needed to use the reader. The examples check a simulation score, compute an angular error, contrast estimated stages, reconstruct held-out marker gains, and inspect the VeloCycle optimization and cHunter lifetimes. One optional example re-fits a marker regression from the saved expression matrices. The phase models are never refitted.

The [table guide](TABLES.md) defines the readouts, controls and method names. The [protocol](PROTOCOL.md) and [additional checks](DIAGNOSTICS.md) distinguish the original endpoints from later analyses. The analysis code is on the [benchmark branch](https://github.com/kmaggs/cocycle-hunter/tree/benchmarks/velocycle-scprisma/benchmarks). Keep the two cohort directories separate.

## Quick start

From the directory containing `reanalysis.py`, load one row per sampled cell. The key is the combination of `cohort`, `task` and `id_hash`. A task names the panel and the draw or fold. The three tables use the same convention.

```python
import numpy as np
from reanalysis import Study

with Study() as original, Study(pooled=True) as pooled:
    task = "prostate_49001"
    print(original.methods(task))
    l1 = original.cells(task)
    all_luminal = pooled.cells(task)
    common = l1.merge(all_luminal, on=["task", "id_hash"], validate="one_to_one", suffixes=("_l1", "_pooled"))
    delta = common.chunter_rad_l1 - common.chunter_rad_pooled
    print(len(common), "matched cells")
    print(abs(np.exp(1j * delta).mean()), "agreement allowing rotation only")
```

This last example looks for an orientation-preserving match. If direction can change between fits, also evaluate the sum of angles and take the larger magnitude. The notebook shows both. For all-cell linear orders, use the stored linear scores.

To export joinable files from the public release, run the command below in that same directory. Use a fresh destination to keep earlier exports. The portable folder already contains these tables.

```bash
python reanalysis.py --export cells
```

```python
import pandas as pd

prostate = pd.read_csv("cells/prostate.csv.gz", dtype={"id_hash": str}, float_precision="round_trip")
one = prostate.query("cohort == 'original' and task == 'prostate_49001'")
assert len(one) == one.id_hash.nunique()
print(one.groupby("sample", sort=False).size())
```

Each export is read back and checked against the in-memory cell table. Empty entries indicate measurements that do not apply to that task. The hash is the first 24 hexadecimal characters of SHA-256 on the UTF-8 source identifier. It is a join key, not an independent observation number. Synthetic row numbers repeat across independent draws. Within a generator use the draw and row identity to pair panels. Do not join unrelated generators on identifiers alone.

| File | Contents and useful comparisons |
|---|---|
| `cells/simulations.csv.gz` | Cell phases, the hidden continuous gradient when present, cell folds, and per-method estimates. Pair `circle_19001` and `mixed_19001` by draw and cell hash. `control_phase` and `control_gradient` are recorded null labels or unused references. |
| `cells/prostate.csv.gz` | Stage, library, sample, luminal subtype and all available orders. Compare `original` and `pooled` using their overlapping cells, or calculate stage means for each complete fit. |
| `cells/fibroblasts.csv.gz` | Marker fold identified by the task, cell fold for evaluating predictions, and per-cell positions from each fitted method. The same cell can appear in multiple tasks. |

### Angles and orders

- `*_rad` is the native fitted coordinate in radians, in the input row order. It can be negative. Use modular arithmetic or unit vectors. Without a shared origin, arithmetic means of angles and direct differences across fits are misleading.
- `*_rank_rad` uses evenly spaced circular ranks, with mean ranks for ties. This changes the distances between cells. Inspect both scales, especially when the original angles cluster. The regression readout for the unrelated gradient asks how much one harmonic of the estimated order reduces out-of-fold error.
- `*_linear` is a score on a line, for PC1 or diffusion pseudotime. Only the chronological triplet calculation wraps the ranks of these controls. The prostate endpoint compares stage directions after one global reversal for the entire fit.
- Population comparisons use paired simulation draws, individual held-out markers or sampling stability as appropriate. Resampled prostate cells and repeated fibroblast folds do not create new biological replicates. Only the simulations have known phases.

## Beyond the cell tables

```python
from reanalysis import Study

with Study() as study:
    task = "mixed_19001"
    print(study.reference(task, "genes")[:4])
    print(study.estimate(task, "chunter", "lifetimes")[:4])
    print(study.estimate(task, "velocycle", "harmonics").shape)
    print(study.estimate(task, "velocycle", "losses")[-5:])
```

`results/references.npz` stores measured labels and identifiers by task. `estimates.npz` stores native coordinates, linear controls, starting angles, rounded permutations, H¹ lifetimes and VeloCycle coefficient means and standard deviations as applicable. `losses.npz` contains VeloCycle loss traces. The matching files in `results/luminal/` refer to pooled luminal draws. Coefficients have three rows in the order of the fitted likelihood basis, intercept, sine and cosine. They follow the stored gene order. The phase-only model supplies no speed or velocity measurement. Full variational samples, entire soft permutation matrices and all cocycle representatives are outside these archives.

The first-draw 3D illustrations live separately under `figures/embedding/`. They include source row indices and full-precision fitted angles before visual alignment. Read `mixed_projection.csv` for both mixed panel sizes and `projection.csv` for isolated cycles. `output/projection.html` lets you rotate these fits offline. Keep these exploratory scores separate from the 20-draw comparison.

### Inspect the prostate embeddings

The [3D viewer](output/androgen.html) and [PDF](output/pdf/androgen.pdf) use the two panels from the first L1 draw. These files contain the new time-one diffusion coordinates of PC1–3. The original cHunter fit used the three PCs directly. The linear diffusion pseudotime control uses a different graph.

```python
import numpy as np
from reanalysis import Study

with Study() as study, np.load("figures/embedding/androgen.npz") as xyz:
    cells = study.cells("prostate_49001")
    np.testing.assert_array_equal(cells.id_hash, xyz["id_hash"])
    cells[["PC1", "PC2", "PC3"]] = xyz["pca"]
    cells[["D1", "D2", "D3"]] = xyz["diffusion"]
    print(cells.groupby("stage")[["D1", "D2", "D3"]].mean())
```

For the 29-gene panel, use `androgen_29.npz` and `prostate_legacy_49001`. Stage centroids in these coordinates differ from the mean angles used for the chronological triplet test.

## Optional local data

With the original work directory or the unzipped portable data, `study.inputs(task)` returns the verified feature and label dictionaries. `study.checkpoint(task, method)` returns the saved fit arrays, including the filtered expression matrix for the reduced scPrisma filtering analysis. The local data contain the source cell IDs. Keep this folder separate from a public results checkout.

- `S` contains the observed spliced layer when available. In the switch and prostate datasets it is the single reference count matrix. In prostate this is total gene-level UMI count. `U` is available only when an unspliced layer exists. `depth` stores the normalization denominator used for that input.
- Prostate fits use the androgen panel for both the VeloCycle PCA initialization and likelihood. The initialization uses the total transcriptome depth. The fitted count offset uses the panel sum. `stage` and `library` are evaluation labels. The broader cohort also includes `subtype`.
- For fibroblasts, `validation_s` and `validation_u` are in the order listed for that task in `results/cap_design.json`. `marker_errors.csv` holds the sufficient sums of squares for comparing regression errors at the specified cell and gene folds. Sum errors before calculating a gain. Use the local arrays for new models of expression.
- `nulls/` and `nulls_full/` contain the observed ring scores followed by 99 independent permutation scores and retained cell counts. The `results/backend/` directory records separate numerical checks.

### Make a portable folder

From the repository root, after completing the fits and verifying the release, run the following.

```bash
source benchmarks/env.sh
python -m benchmarks.data_bundle
```

The builder verifies the input and fit fingerprints and compares stored prediction fields against the original checkpoints. It creates `benchmarks/.run/chunter-reanalysis/` and a ZIP beside it, leaving prior copies in place. A different name starting with `chunter-reanalysis` can be passed with `--name`. The bundle has its own manifest because the public manifest also covers source files outside the folder. To verify after extracting, run `shasum -a 256 -c SHA256SUMS` from inside the folder.
