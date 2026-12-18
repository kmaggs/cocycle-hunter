# Three tests of cyclic order in single-cell data

We compare cHunter, a PC1–PC2 angle, [VeloCycle](https://doi.org/10.1038/s41592-024-02471-8) and [scPrisma](https://doi.org/10.1038/s41587-023-01663-5) on three questions. Each method fits the same cells and features within a panel. The available observations and the meaning of a good result differ by dataset.

| Benchmark | What the methods see | What we check independently |
|---|---|---|
| **Simulated processes** | Counts from a cycle alone, a cycle with an independent gradient and a second recurrent model | Recovery of the true phase and gene peaks, prediction of the unrelated gradient, and behavior on negative controls |
| **Cultured fibroblasts** | Training genes from human cells undergoing the cell cycle | Whether inferred order predicts expression of 73 markers held out across five folds, and the direction of spliced versus unspliced RNA peak separation |
| **Mouse prostate regeneration** | Androgen-response counts in shuffled L1 cells from 22 libraries, with a paired L1/L2/L3 sensitivity | Whether the inferred order recovers the sequence of 11 experimental stages, how tightly each stage clusters and whether late regeneration approaches intact samples |

The simulation measures accuracy against a known phase. The biological datasets supply indirect validation. They contain no ground-truth phase for individual sequenced cells. No comparison here estimates or validates RNA velocity.

The [worked fibroblast example](TABLES.md#how-to-reproduce-a-fibroblast-score) follows one hidden gene from sequencing depth and cell order to a score. It also shows how to recover the 73-gene medians directly from the error sums.

See [the protocol frozen before production fitting](PROTOCOL.md), [the follow-up checks](DIAGNOSTICS.md), [the methods and applicability notes](METHODS.md) and [the guide to tables and prediction archives](TABLES.md). Settings that change the PC count, RNA representation, estimator configuration or software environment are checks **within** these three benchmarks.

## Inspect the simulated cycles

The [separate 150-gene study](pilot150/RESULTS.md) asks whether a ring is detectable and how well fitted angles recover the simulated cycle. See the [100-draw ring benchmark](output/pdf/ring-detection.pdf), [phase comparisons](output/pdf/preprocessing-150.pdf), [interactive point clouds](output/preprocessing-150.html) and [reproduction guide](pilot150/README.md). These follow-up experiments leave the three original benchmarks unchanged.

The [polar angle viewer](output/projection.html) compares cHunter and the projected angle on the same 3D positions. Switch between isolated cycles and mixtures with 150 or 300 genes per process. The [PDF](output/pdf/projection.pdf) shows two camera views for each mixed panel, followed by the isolated examples. These plots use only draw 19001, with the same 3,000 cells throughout. [Mixed scores](figures/embedding/mixed_projection.csv) and [isolated scores](figures/embedding/projection.csv) can be read directly.

Download and open the [rotatable single-draw comparison](output/single-example.html) locally or see its [PDF](output/pdf/single-example.pdf). It opens with cHunter on three PC scores and on a diffusion map built from those same scores. Drag a panel to rotate all views. Use **Axes 1–2** to look along the third axis. Selecting a cell highlights it across the six panels. The [150- and 300-gene viewer](output/gene-count.html) holds the 3,000 cells fixed. A [static view](output/pdf/pc-diffusion-150.pdf) shows the smaller panel. The [multi-example viewer](output/synthetic-3d.html) and [four-page PDF](output/pdf/synthetic-3d.pdf) compare resistance and PCA for the isolated cycle, mixture and switch. These [illustrations](DIAGNOSTICS.md#reading-the-3d-examples) are separate from the across-draw comparisons.

## Inspect the prostate cells

The [paired 3D plots](output/androgen.html) and [four-page PDF](output/pdf/androgen.pdf) show the same 1,100 cells in the first L1 draw. Switch between 94 and 29 androgen-response genes and select stages to follow their positions. The diffusion map here was computed after fitting the main benchmark. The original cHunter fits use PC1–3 directly. [Details and array names](DIAGNOSTICS.md#androgen-response-in-three-dimensions)

## Reanalyze the saved estimates

See the [notebook](reanalysis.ipynb) and [quick start](REANALYSIS.md) to recover cell-level angles, linear scores, labels, expression prediction errors and fit diagnostics. The reader only needs NumPy and pandas. After fitting and verifying the release, `python -m benchmarks.data_bundle` creates a local ZIP with the same examples, joinable cell tables and the input and checkpoint files. It includes source identifiers and stays outside Git.

## Reproduction

Run shell commands from the repository root. The analysis uses CPU execution, Python 3.10.17, [uv](https://docs.astral.sh/uv/), Git and curl. The benchmark environment is separate from the project's default environment. Downloaded counts, individual fit checkpoints and partial outputs stay in the ignored `benchmarks/.run/` directory.

```bash
bash benchmarks/setup.sh
source benchmarks/env.sh
python -m pytest -q benchmarks
```

The shared environment starts from the repository lock and adds the exact versions listed in [extra-requirements.txt](extra-requirements.txt). The [setup script](setup.sh) checks out the exact scPrisma commit and installs its source and the VeloCycle 0.1.0.5 wheel without replacing the shared dependencies. The wheel pins its entire historical notebook stack. For that reason, a package consistency check reports incompatible VeloCycle pins in the shared environment. A second environment below uses all of its original pins.

### Prepare the data

```bash
python -m benchmarks.acquire
python -m benchmarks.simulate
python -m benchmarks.fibroblasts
python -m benchmarks.prostate
python -m benchmarks.luminal prepare
```

[Capolupo fibroblasts](https://zenodo.org/records/12517650) and [Karthaus prostate](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE146811) come from their public deposits. The code verifies the inputs before fitting. The simulation uses the existing [Lederer generator](../examples/Synthetic/lederer_utils.py) and the [recurrent model](simulate.py). Model inputs contain counts, depths and a feature mask. Distinct truth files contain cell IDs, outcomes and annotation fields. Time labels are used to balance sampling and evaluate predictions only.

### Fit the models

```bash
python -m benchmarks.run
python -m benchmarks.prisma_numpy
python -m benchmarks.prisma_spectrum
python -m benchmarks.sensitivity chunter2_su
python -m benchmarks.ring_nulls
python -m benchmarks.full_ring
python -m benchmarks.luminal fit
```

`benchmarks.run` runs the main comparison and most sensitivities. It fits the 100-step scPrisma ordering before the reduced mixture filter. The two additional scPrisma commands check the CPU tutorial and a matched change in alpha estimation. The ring tests operate on the cHunter geometry. Use [DIAGNOSTICS.md](DIAGNOSTICS.md) to distinguish the exploratory full-size topology analysis from the smaller prespecified controls.

The VeloCycle dependency check needs a second Python executable. Keep the activated shell settings.

```bash
uv venv --python 3.10.17 benchmarks/.run/venv-pinned
pinned=benchmarks/.run/venv-pinned/bin/python
uv pip install --python "$pinned" velocycle==0.1.0.5
uv pip check --python "$pinned"
"$pinned" -m benchmarks.sensitivity velocycle_pinned
```

A complete run takes hours. For a small first run use `python -m benchmarks.run --groups circle_small --stop 1` after generating the simulations. The fitting commands support task subsets. Split work by group or non-overlapping index ranges. Never launch two processes for the same fit. Multiple `full_ring` processes coordinate through per-draw file locks. Stage test permutations are common to all draws and methods.

A successful checkpoint is reused when its hashes match. Use `python -m benchmarks.audit --progress` to verify currently available fits. Retain failure records and inspect any discrepancy before a rerun. Use a different `CHUNTER_WORK` directory for a fresh campaign. Reruns across operating systems or BLAS libraries can differ numerically, especially for nearly uniform soft permutation matrices.

With dense spliced and unspliced arrays, VeloCycle 0.1.0.5 prints `except` when its preprocessing helper switches from the sparse-matrix accessor to the dense input path. Use the per-fit status and audit results to check completion. On fibroblasts the adapter check also compares the full optimization histories between input paths.

### Score and audit

```bash
python -m benchmarks.provenance
python -m benchmarks.audit
python -m benchmarks.evaluate
python -m benchmarks.exact_test
python -m benchmarks.luminal score
python -m benchmarks.recheck
python -m benchmarks.viewer
```

A full analysis checks the planned fits, input and truth fingerprints, source hashes, array shapes, rounded permutations and training histories. The exact stage test enumerates all 1,814,400 distinct assignments up to rotation and reversal. It checks the primary Monte Carlo calculation. Development previews are segregated under the work directory.

Runtime is elapsed time per operation under concurrent CPU load, including any first-use package compilation. Memory is the worker's cumulative high-water mark. Neither is a controlled performance comparison. The records preserve numerical warnings even when the results pass finite-value and independent consistency checks.

The pooled luminal check has a distinct working directory and adds 200 fits to the initial 1,678. It pairs each L1 draw with one draw from the eligible L1, L2 and L3 cells in the same libraries. The sampling design and timing of this addition are in [DIAGNOSTICS.md](DIAGNOSTICS.md). `luminal prepare` needs the L1 inputs and original GEO files. It never changes them. `luminal score` reads the finished primary predictions.

Open `benchmarks/output/prostate.html` locally to compare stage means before and after pooling. Choose a method, panel, angle spacing and draw. The first table gives mean agreement across draws and the selected pair's scores. The connected dots show each stage's shortest angular distance from intact, which is invariant to direction. The individual triplet comparison below it uses forward angles and the single global direction of each fit. The page works offline and uses only aggregate stage measurements.

### Repeat the numerical check on Apple silicon

The original macOS runs included matrix multiplication warnings. We used the two alternative arm64 wheels already in `uv.lock` for a separate comparison. This check applies to the macOS 14+ arm64 CPython 3.10 environment with Accelerate in both NumPy and SciPy. It is independent of the main analysis. The archived comparisons can be checked on other platforms without installing the alternative wheels. Run the score step after both primary and pooled results have been computed.

```bash
source benchmarks/env.sh
uv pip install --python "$PWD/benchmarks/.venv/bin/python" --no-deps --require-hashes \
  --target benchmarks/.run/openblas -r benchmarks/openblas-mac-requirements.txt
python -m benchmarks.backend fit
python -m benchmarks.backend score
python -m benchmarks.backend verify
```

The alternative numerical libraries are confined to the child process. Each run records the loaded build and thread counts and reads the same blinded feature files. This check refits three-PC cHunter and PCA. It adds no independent biological samples or new simulation draws.

### Check the release

From a checkout containing the results, the following command verifies recorded predictions, denominators, source hashes and tables without downloading expression data or retraining the models.

```bash
source benchmarks/env.sh
python -m benchmarks.verify_release
```

For a closer check, run the input preparation commands and `python -m benchmarks.recheck`. This recalculates held-out marker predictions and RNA peaks with pivoted QR, checks gradient gains, and counts chronologically ordered stage triplets directly, including both library series. The [GEO reader](geo_counts.py) streams the two large DEFLATE chunks in bounded blocks. It verifies the sparse indices, nonzero integer counts, annotation join and selected feature identities.

### Build a fresh report

The figures and report use an independent publishing environment. The TeX inserts are generated from completed numerical tables. Build these after scoring and review any errors or failed comparisons before recording new checksums.

```bash
uv venv --python 3.10.17 benchmarks/.run/publishing
publisher=benchmarks/.run/publishing/bin/python
uv pip install --python "$publisher" -r benchmarks/publication-requirements.txt
"$publisher" -m benchmarks.plots
"$publisher" -m benchmarks.report
python -m benchmarks.paper
python -m benchmarks.verify_release --record
python -m benchmarks.verify_release
```

To regenerate the optional 3D figures, run the commands below after the simulation and prostate fits. To render directly from the saved arrays, use only the five publishing commands. The fitting commands replace the stored example arrays. Regenerate the checksums after changing the displays.

```bash
python -m benchmarks.embedding
python -m benchmarks.one_example
python -m benchmarks.half_panel
python -m benchmarks.mixed_projection
python -m benchmarks.androgen
"$publisher" -m benchmarks.embedding_views
"$publisher" -m benchmarks.example_views
"$publisher" -m benchmarks.projection
"$publisher" -m benchmarks.projection_views
"$publisher" -m benchmarks.androgen_views
```

The replay regenerates all primary and pooled inputs from the source data and checks every file against the fitting inputs. It uses the active environment unless `--python` specifies another interpreter. To reproduce the fresh-environment check in the original run, use the commands below after generating inputs. This step creates the provenance file, so it precedes the final checksum step.

```bash
clean="$PWD/benchmarks/.run/reproduce"
BENCHMARK_VENV="$clean/venv" CHUNTER_WORK="$clean" bash benchmarks/setup.sh
python -m benchmarks.provenance --python "$clean/venv/bin/python"
```

The historical 29-gene comparison uses the raw-count workflow on both cell populations. It isolates the feature panel within the benchmark. It cannot reproduce a separate analysis with density selection, smoothing, a broader baseline, or a different normalization.
