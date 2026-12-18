# Detecting and reconstructing a cycle in simulated expression

[Ring detection report](../output/pdf/ring-detection.pdf) · [Phase report](../output/pdf/preprocessing-150.pdf) · [Interactive 3D comparison](../output/preprocessing-150.html) · [Manuscript table](../figures/pilot150/tables/independent/ring-detection.tex) · [Results](RESULTS.md) · [Data dictionary](TABLES.md)

This is a separate synthetic experiment on the benchmark branch. It leaves the original three-study comparison and the cHunter package unchanged. It answers two questions.

1. **Detection.** Is the observed loop unusually prominent relative to data with the same distribution of counts in each gene but independent gene shuffles? How often does a genuinely open trajectory pass?
2. **Phase recovery.** On a true cycle, do the fitted angles agree with simulated phase? In mixtures, how much do those angles also track the unrelated gradient?

The main detection comparison uses 100 independent draws of 600 cells and a fixed stronger local PCA recipe. The main phase comparison uses 20 different draws of 3,000 cells and a lighter local PCA recipe. The independent permutation test at 3,000 cells uses adjusted diffusion. Those are separate comparisons. Every panel has 150 genes per component, giving 300 genes for a mixture. No cell is removed after observing the scores.

Open the downloaded HTML file locally to rotate clouds together. The 600-cell viewer includes every original and independent draw for the primary pair of methods. The 3,000-cell viewer includes the development case and typical and weak examples. Fitted and true phase colours use a single rotation and optional reflection per fit. Only the display and scoring use simulated labels. The PDF phase report includes the initial 55-neighbour comparison, the wider screen and the independent check.

## Run only the independent detection benchmark

Use the repository root, a C++17 compiler, Python 3.10.17 and the same isolated environment as [the main benchmark](../README.md). The existing setup script installs the project and pinned dependencies. It does not download the biological datasets. No old simulation files, model fits, patient data, network calls at fitting time or GPU are needed for the independent benchmark.

```bash
bash benchmarks/setup.sh
uv pip install --only-binary :all: --no-deps --python benchmarks/.venv/bin/python \
  --target benchmarks/.run/pilot150/geometry-tools 'gudhi==3.11.0'
# On Apple Silicon with Python 3.10, match the OpenBLAS wheels used in this study.
uv pip install --no-deps --python benchmarks/.venv/bin/python \
  --target benchmarks/.run/openblas -r benchmarks/openblas-mac-requirements.txt
source benchmarks/pilot150/env.sh
python -m pytest -q benchmarks/pilot150/test_pilot.py
python -m benchmarks.pilot150.empirical all
```

Skip the macOS-specific wheels on other platforms. The shared environment already contains NumPy and SciPy. The pilot environment script restricts numerical libraries to one thread per worker. The first persistence run builds a small shared library locally from [lune.cpp](lune.cpp).

The independent command generates the 100 simulation draws, computes paired permutations, fits observed phases on both positives and exports the tables. It prints the primary two-method table. The parts `generate`, `permutations`, `phases` and `export` can also run in order as separate commands. To parallelize, finish `generate`, run several copies of `python -m benchmarks.pilot150.empirical permutations` in separate processes and let all copies finish before `phases`. Workers coordinate with per-panel file locks. Phase workers can similarly share their own batch.

There are 250,000 observed or shuffled fits in the independent detection comparison, plus 1,000 observed phase fits. Checkpoints in `benchmarks/.run/pilot150` are resumable after interruption. Use an empty `CHUNTER_WORK` for a fresh campaign after changing a recipe or numerical library. Raw inputs and interval arrays are intentionally kept out of Git. The standalone export is under [tables/independent](../figures/pilot150/tables/independent).

## Reproduce the complete pilot

Run the steps below in addition to the independent benchmark. The first three commands recreate the original synthetic inputs and reference ring scores if they are absent. Use a clean working directory for that reconstruction. No biological benchmark is run.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.simulate
python -m benchmarks.run --groups shuffle arc circle_small mixed_small --methods chunter
python -m benchmarks.ring_nulls

# Reproduce the initial 55-neighbour illustration from the tracked half-panel archive.
python -m benchmarks.manifold_smoothing
python -m benchmarks.manifold_views

# Development, 19 internal follow-ups and fresh evaluation.
python -m benchmarks.pilot150.generate independent
python -m benchmarks.pilot150.labels
python -m benchmarks.pilot150.fresh
python -m benchmarks.pilot150.polar
python -m benchmarks.pilot150.plan
python -m benchmarks.pilot150.jobs calibrate test diagnostics
python -m benchmarks.pilot150.run gene_robustnb_normal_300_6 --conditions mixed --first 21101 --last 21120
python -m benchmarks.pilot150.ring
python -m benchmarks.pilot150.replication controls permutations

# Audit archives before making tables or showing examples.
python -m benchmarks.pilot150.tables initial
python -m benchmarks.pilot150.tables reanalysis
python -m benchmarks.pilot150.tables all
python -m benchmarks.pilot150.projections
python -m benchmarks.pilot150.small_projections
python -m benchmarks.pilot150.replay
python -m benchmarks.pilot150.precision
python -m benchmarks.pilot150.examples
python -m benchmarks.pilot150.fresh_view
python -m benchmarks.pilot150.offline
python -m benchmarks.pilot150.verify
python -m benchmarks.pilot150.bundle
```

The [implementation hashes](implementation.sha256) document the analysis code at release. The [design records](plans.sha256) document individual decisions and extensions.

The supplementary numerical checks can take hours on a single CPU. Parallel jobs can share queues for `jobs`, `ring`, `replication` and `confirmation`. Run the original project setup and simulation commands only once. Dense 3,000-cell cHunter fits use considerably more memory than score-only jobs. Do not add the larger simulations to the original publication tables without identifying them as follow-up work.

The publication scripts read completed tables and figure PDFs. They do not fit any models. From the repository root, use a separate environment.

```bash
uv venv --python 3.10.17 benchmarks/.run/publishing
uv pip install --python benchmarks/.run/publishing/bin/python -r benchmarks/publication-requirements.txt
PYTHONPATH= benchmarks/.run/publishing/bin/python -m benchmarks.pilot150.publication all
```

See [the archive guide](REANALYSIS.md) for cell-level analysis with NumPy alone. The bundled reader verifies every payload before reuse. Recomputations across BLAS libraries and compilers can differ at floating-point precision. The archived Monte Carlo shuffles and labels are deterministic.

## Which data informed the choices?

| Record | Data used | Decision |
|---|---|---|
| [Development and internal check](design.md) | 19001, then 19002–19020 | Choose count adjustment, local PCA and diffusion. The screen includes unsuccessful methods in [screening.tsv](screening.tsv). |
| [Independent panel design](independent.md) | 21001–21039 for calibration, 21101–21120 for evaluation | Fix how 150-gene cutoffs are estimated from negatives and assess phase on every positive. |
| [Mixed extension](mixed.md) | Same underlying cells as the corresponding isolated conditions | Add an independent gradient and test a two-dimensional local tangent plane. |
| [Original table](ring-design.md) | Original reduced draws 19001–19020 | Use the original 600-cell panels and the same shuffle sequences. These draws are exploratory. |
| [Large-panel replication](replication.md) | 21101–21120 | Select diffusion for the 3,000-cell permutation test based on the earlier internal comparisons. Use separate 300-gene calibration controls. |
| [Independent 600-cell study](confirmation.md) | 22001–22100 | Select the 60-neighbour, six-pass method after inspecting part of the original table. Fix this comparison before new simulation. |
| [Phase diagnostics](diagnostics.md) | 21101–21120 reused | Compare ordinary averaging, three diffusion coordinates and alternative polar projections after observing some results. |
| [Stronger smoothing at 3,000 cells](scale.md) | 21101–21120 reused | Fit 300 neighbours and six passes on every mixture. Contrast local PCA with averaging on the existing 600-cell runs. |

After inspecting the 100-draw summary, we applied the earlier [axis selection rule](diagnostics.md) to all 600-cell positive panels. The additional angle comparisons are exploratory. No projection or detection is chosen using true phase.

These dated records describe the local analysis order. There was no external preregistration. Seed ranges with different IDs are independent draws from one generator. Within each seed the conditions and methods are paired. A 600-cell subset from a 190xx panel is not independent of its 3,000-cell parent.

## What the evidence can support

The ring-score test is a new within-gene permutation benchmark around cHunter's topological statistic. The package's existing `permutation_pvalue` samples random gene sets and answers a different question. The two should be distinguished in a paper.

[VeloCycle](https://www.nature.com/articles/s41592-024-02471-8) infers phase on an assumed circular manifold and tests velocity with suitable RNA layers. Its [optional gene-selection model](https://github.com/lamanno-epfl/velocycle/blob/412716b0cb42bd22dd4e1e8b23b2cacde30a7d98/velocycle/phase_inference_model.py#L398-L439) concerns individual genes. [scPrisma](https://www.nature.com/articles/s41587-023-01663-5) fits a chosen template and describes a projection-proportion diagnostic for convergence, with no universal threshold. We did not find a corresponding calibrated dataset-level ring call in the published phase workflows. Their phase estimates do not count as detections or false positives. Another statistic could be wrapped in a comparable null test.

This simulation does not compare de novo pathway discovery. It supplies the gene panels. It also does not validate a transfer of the smoothing parameters to biological samples or change the original project settings.
