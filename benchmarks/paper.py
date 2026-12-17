"""Build manuscript inserts from complete numerical tables, never from previews."""

import json

import numpy as np

from .evidence import CORE, DISPLAY, Evidence, interval, percent, probability
from .storage import HERE, OUT

PAPER = HERE / "paper"


def observed_range(values):
    low, high = int(min(values)), int(max(values))
    return f"{low:,}" if low == high else f"{low:,}--{high:,}"


def join(items):
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def pct(x):
    return percent(x).replace("%", r"\%")


def four(measure, fmt=lambda x: f"{x:.3f}"):
    return join([f"{DISPLAY[m]} {fmt(measure(m))}" for m in CORE])


def ci(row):
    if row["n"] != 20:
        raise ValueError("Incomplete paired simulation contrast")
    return "$" + interval(row).replace(" [", r"\ [") + "$"


def table(e):
    rows = []
    for m in (*CORE, "scprisma_alpha"):
        if m not in CORE:
            rows.append(r"\hline")
        fields = [
            DISPLAY[m] if m in CORE else r"scPrisma$^{*}$",
            f"{e.sim(m, 'circle')['mean']:.3f}",
            f"{e.sim(m)['mean']:.3f}",
            pct(e.markers(m)["median"]),
            pct(e.stage(m).agreement),
            "$" + probability(e.stage(m).holm_4) + "$" if m in CORE else "---",
        ]
        rows.append(" & ".join(fields) + r" \\")
    return (
        r"""\begin{table}[htbp]
\centering
\caption{\textbf{Comparison of inferred cell orders across three datasets.}}
\label{tab:matched-orders}
\begingroup
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrr}
\hline
 & \multicolumn{2}{c}{Simulation} & Fibroblasts & \multicolumn{2}{c}{Prostate} \\
Method & Cycle & Mixture & Gain & Triplets & Adj.\ $P$ \\
\hline
"""
        + "\n".join(rows)
        + r"""
\hline
\end{tabular}
\par\smallskip
\begin{minipage}{\linewidth}\raggedright\small
All scores use circular ranks. Simulation entries give mean agreement with known phase over 20 independent draws (maximum 1).
Gain is the median reduction in held-out squared error for 73 spliced marker genes with the small training panel.
The triplet column gives the mean percentage of correctly ordered stage triples over 20 balanced subsamples.
The Holm-adjusted $P$ values apply only to the four primary prostate tests.
The extra scPrisma run ($^{*}$) estimates $\alpha$ from the data. This post hoc check is outside the primary family. VeloCycle uses total counts as an exploratory proxy in prostate.
\end{minipage}
\endgroup
\end{table}"""
    )


def simulation(e):
    v = e.compare("chunter", "velocycle")
    rank_joint = e.joint("velocycle")
    native_joint = e.joint("velocycle", "arc_native")
    s = e.compare("chunter", "scprisma")
    a = e.compare("chunter", "pca")
    isolated = e.compare("chunter", "velocycle", panel="circle")
    leakage = four(lambda m: e.sim(m, metric="arc_gain")["mean"])
    association = four(lambda m: e.sim(m, metric="arc_dcor")["mean"])
    native = four(lambda m: e.sim(m, metric="native")["mean"])
    switch = four(lambda m: e.sim(m, "switch", "gene_agreement")["mean"])
    chance = four(lambda m: e.sim(m, "shuffle", "accidental_agreement")["mean"])

    def setting(m):
        return f"{e.sim(m, 'circle')['mean']:.3f} and {e.sim(m)['mean']:.3f}"

    def recovery(representation):
        estimates = []
        for metric in ("arc_gain", "cycle_gain"):
            row = e.one("filter_summary", representation=representation, metric=metric)
            if row["n"] != 20:
                raise ValueError("Incomplete filtering comparison")
            estimates.append(pct(row["mean"]))
        return " and ".join(estimates)

    def hits(panel):
        return int(e.one("ring_summary", panel=panel)["p_le_0.05"])

    return rf"""\par\noindent\textbf{{How does an independent process affect cycle recovery?}}
We compared cHunter, the angle in the first two principal components (PCA), VeloCycle~\cite{{lederer_statistical_2024-1}} and scPrisma~\cite{{karin_scprisma_2023}} on 20 paired simulations (Table~\ref{{tab:matched-orders}}, Figure~\ref{{fig:bench-sim}}).
For an isolated cycle, the mean difference in rank agreement for cHunter minus VeloCycle was {ci(isolated)} (95\% paired bootstrap interval).
After adding an independent expression gradient, the differences for cHunter relative to VeloCycle, scPrisma and PCA were {ci(v)}, {ci(s)} and {ci(a)}, respectively.
In a post hoc comparison with the same scPrisma implementation and a data-derived spectral parameter $\alpha$, the corresponding difference for cHunter was {ci(e.compare("chunter", "scprisma_alpha"))}.
Mean agreement using the original angles in the mixture was {native}. With this spacing, the cHunter minus VeloCycle difference was {ci(e.compare("chunter", "velocycle", "native"))}.
Mean predictive gain for the unrelated gradient was {leakage}, with a paired difference of {ci(e.compare("chunter", "velocycle", "arc_gain"))} for cHunter minus VeloCycle. Mean distance correlations with the gradient were {association}. Low gradient predictability is informative only when cycle recovery is high.
In a post hoc check, cHunter achieved both higher rank agreement and lower gradient predictability than VeloCycle in {rank_joint.first_both}/20 mixtures. VeloCycle achieved both in {rank_joint.second_both}/20. With each method's original angle spacing, the corresponding counts were {native_joint.first_both}/20 and {native_joint.second_both}/20. These counts give equal weight to small and large differences.

We separately varied settings used in the original simulations.
When spliced and unspliced features were concatenated, cHunter agreement for isolated and mixed cycles, respectively, was {setting("chunter2_su")} with two principal components and {setting("chunter_su")} with three.
For VeloCycle with 200 updates, the corresponding agreements were {setting("velocycle200")}.

In the separate recurrent transcription model, mean agreement with the noiseless ordering of gene peaks was {switch}.
After independently shuffling each gene of the reduced cycle, mean agreement with the original cell labels was {chance}.
Recovery of a known phase and evidence for a ring were distinct questions. At nominal $P\leq0.05$, the cHunter ring score exceeded the within-gene shuffle reference in {hits("circle_small")}/20 reduced isolated cycles and {hits("mixed_small")}/20 reduced mixtures.
A subsequent analysis at full size gave {hits("circle")}/20 and {hits("mixed")}/20, compared with {hits("arc_full")}/20 open arcs and {hits("shuffle_full")}/20 shuffled controls.

We also asked whether removing a cycle preserved information about the independent gradient.
In reduced mixtures, mean predictive gains for the gradient and cycle, respectively, were {recovery("unfiltered")} before filtering, {recovery("scprisma_filter")} after scPrisma filtering and {recovery("chunter_residual")} after subtracting the first harmonic of the cHunter order.
This readout favors preservation of the gradient and removal of the cycle. It assesses the resulting expression matrix separately from phase recovery."""


def fibroblasts(e):
    large = four(lambda m: e.markers(m, "cap_large")["median"], pct)
    larger_diff = e.one(
        "marker_contrasts", panel="cap_large", scale="rank", adjustment="depth", first="chunter", minus="velocycle"
    )
    direction = join([f"{DISPLAY[m]} {int(e.markers(m).offset_positive)}/{int(e.markers(m).offset_n)}" for m in CORE])
    small = e.select("marker_contrasts", panel="cap", scale="rank", adjustment="depth", first="chunter").set_index(
        "minus"
    )
    diff = join([f"{small.loc[m, 'median'] * 100:+.2f} versus {DISPLAY[m]}" for m in ("pca", "velocycle", "scprisma")])
    return rf"""\par\noindent\textbf{{Prediction of withheld cell-cycle markers.}}
We asked whether the inferred order predicts spliced expression of genes excluded from phase estimation in cycling human dermal fibroblasts~\cite{{capolupo_sphingolipids_2022,lederer_statistical_2024-1}}.
With the small training panel, median paired differences in predictive gain for cHunter in percentage points were {diff} (Table~\ref{{tab:matched-orders}}, Figure~\ref{{fig:bench-cap}}).
We calculated each paired difference for the same gene before taking the median. For example, cHunter gave a larger gain than VeloCycle for {int(small.loc["velocycle", "positive"])} of 73 markers. The median gain over all markers was {pct(e.markers("chunter")["median"])} for cHunter and {pct(e.markers("velocycle")["median"])} for VeloCycle. Taking the median separately for each method can give a different ordering.
With the larger training panel, median gains were {large}.
On this panel the median paired difference for cHunter minus VeloCycle was {100 * larger_diff["median"]:+.2f} percentage points. VeloCycle gave greater gains for {int(larger_diff["negative"])} of 73 markers.
The choice of spectral parameter mattered for scPrisma. In the post hoc analysis with fitted \(\alpha\), the median gains were {pct(e.markers("scprisma_alpha")["median"])} on the small panel and {pct(e.markers("scprisma_alpha", "cap_large")["median"])} on the large panel. The NumPy implementation gave {pct(e.markers("scprisma_numpy")["median"])} and {pct(e.markers("scprisma_numpy", "cap_large")["median"])}, respectively.
Under an orientation defined by eight separate markers, the numbers of held-out genes whose fitted spliced peak followed the unspliced peak were {direction}.
These readouts assess expression coherence and relative peak positions in the sampled cells. The experiment supplies no independent phase or velocity labels for individual sequenced cells."""


def prostate(e):
    significance = [DISPLAY[m] for m in CORE if e.stage(m).holm_4 <= 0.05]
    exact = e.tables["prostate_exact"].set_index("method")
    if set(significance) != {DISPLAY[m] for m in CORE if exact.loc[m, "exact_holm_4"] <= 0.05}:
        raise ValueError("Exact and sampled inferences differ. Discuss the discrepancy explicitly.")
    if significance:
        sentence = (
            join(significance)
            + r" reached the Holm-adjusted $P\leq 0.05$ threshold for agreement with the sequence of interventions."
        )
    else:
        sentence = r"None of the four methods reached the Holm-adjusted $P\leq 0.05$ threshold for agreement with the intervention sequence."
    ret = four(lambda m: e.prostate(m).contrast, lambda x: "$" + f"{x:+.2f}" + "$")
    old = four(lambda m: e.stage(m, "prostate_legacy").agreement, pct)
    native = four(lambda m: e.stage(m, scale="native").agreement, pct)
    high = int(e.fit("chunter", "prostate").high_concentration)
    native_return = e.prostate("chunter", scale="native").contrast
    comparisons = e.select(
        "prostate_contrasts", panel="prostate", scale="rank", metric="triplets", first="chunter"
    ).set_index("minus")
    paired = join(
        [f"{100 * comparisons.at[m, 'mean']:+.2f} versus {DISPLAY[m]}" for m in ("pca", "velocycle", "scprisma")]
    )
    return rf"""\par\noindent\textbf{{Recovery of the intervention sequence in luminal cells.}}
We withheld the collection times of L1 cells during fitting, then tested whether the inferred order recovered the chronology of androgen withdrawal and add-back~\cite{{karthaus_regenerative_2020}} (Table~\ref{{tab:matched-orders}}, Figure~\ref{{fig:bench-prostate}}).
{sentence} Exhaustive stage relabeling yielded the same decisions.
The mean paired differences in triplet agreement for cHunter in percentage points were {paired}. These differences are descriptive. The adjusted tests assess agreement with the stage sequence separately for each method.
Linear orderings based on PC1 and diffusion pseudotime gave {pct(e.stage("pc1").agreement)} and {pct(e.stage("dpt").agreement)} triplet agreement, respectively.
For the historical 29-gene panel, agreement was {old}.
In the post hoc scPrisma analysis with fitted \(\alpha\), agreement was {pct(e.stage("scprisma_alpha").agreement)} on the main panel and {pct(e.stage("scprisma_alpha", "prostate_legacy").agreement)} on the 29-gene panel.
On the main panel, the mean decrease in angular distance from intact samples between late castration and late regeneration was {ret} radians after rank spacing. Positive values indicate a return toward the intact mean.
Keeping the original angular spacing gave triplet agreement of {native}. The original cHunter angles had a resultant length above 0.90 in {high}/20 fits and gave a mean distance contrast of \({native_return:+.2f}\) radians. Rank spacing can expand a narrow arc and move the stage means.
These cross-sectional samples capture a single withdrawal and recovery sequence. They cannot establish periodic recurrence or the trajectory of any individual cell."""


def composition(e):
    meta = e.exchanges()
    main = e.pooled("chunter")
    legacy = e.pooled("chunter", "prostate_legacy")
    shifts = four(lambda m: 100 * e.pooled(m).delta, lambda x: "$" + f"{x:+.2f}" + "$")
    stable = four(lambda m: e.pooled(m).shared_rank_agreement_median)
    native_shifts = four(lambda m: 100 * e.pooled(m).native_delta, lambda x: "$" + f"{x:+.2f}" + "$")
    changes = e.tables["luminal_inputs"]
    changed = changes.loc[changes.added.notna() | changes.removed.notna()]
    if (
        len(changed) != 1
        or changed.iloc[0].added != "Mak"
        or changed.iloc[0].panel != "prostate"
        or changed.removed.notna().any()
    ):
        raise ValueError("Update the description of paired feature differences")
    return rf"""In a post hoc check we included all three luminal subtypes while keeping the same libraries and sample sizes (Figure~\ref{{fig:bench-composition}}).
Across the paired draws, L2 and L3 cells replaced {meta["low"]}--{meta["high"]} of the 1,100 L1 cells.
The mean changes in stage agreement on the main panel, in percentage points, were {shifts} after rank spacing and {native_shifts} with the original angles.
For cHunter, the mean absolute changes after refitting were {100 * main.delta_abs_mean:.2f} points on the main panel and {100 * legacy.delta_abs_mean:.2f} on the 29-gene panel (signed change on the latter, \({100 * legacy.delta:+.2f}\) points).
When we kept pooled rank angles fixed and omitted L2 and L3 only during scoring, the corresponding mean absolute changes were {100 * main.omission_delta_abs_mean:.2f} and {100 * legacy.omission_delta_abs_mean:.2f} points.
Median order agreement between fits on the L1 cells shared by each pair was {stable}.
These comparisons describe sensitivity to subtype composition under the same sampling scheme."""


def methods(e):
    meta = json.loads((e.root / "prostate_design.json").read_text())
    cap = json.loads((e.root / "cap_design.json").read_text())
    small, large, mouse = [e.select("inputs", panel=p) for p in ("cap", "cap_large", "prostate")]
    checks = e.summary()
    agree = (
        "reproduced all paired spliced fits exactly"
        if checks["all_agree"]
        else "differed from the paired fits in at least one fold"
    )
    sensitivity = four(lambda m: e.markers(m, adjustment="depth_prefix")["median"], pct)
    exceed = e.solver_errors("scprisma")
    exceed_alpha = e.solver_errors("scprisma_alpha")
    n1, n2 = (int(e.fit("chunter", p).high_concentration) for p in ("circle", "mixed"))
    backend = e.backend()
    replay = ""
    if backend:
        mantissa, exponent = f"{backend['maximum']:.2e}".split("e")
        replay = rf"""Matrix multiplication warnings prompted a separate numerical check. We repeated all {backend["n"]} three-component cHunter and corresponding PCA fits with the same versions of NumPy and SciPy using OpenBLAS in place of Accelerate. For cHunter, the sorted persistence lifetimes were identical in {backend["identical"]}/{backend["n"]} pairs. After allowing rotation and reversal, the maximum angular discrepancy across cells was \({mantissa} \times 10^{{{int(exponent)}}}\) radians. We retained the original fits."""
    return rf"""\subsubsection*{{Matched comparisons of cell ordering}}
\par\noindent\textbf{{Inputs and estimators.}}
We compared the four estimators using the same shuffled cell order and shared gene panel for each comparison.
We excluded genes detected in fewer than three cells, constant features and cells with no remaining panel counts.
For cHunter, PCA and scPrisma, we used log-transformed counts per 10,000 with a pseudocount of one, without imputation.
We used spliced expression where available and analyzed concatenated spliced and unspliced features separately in the paired simulations.
The cHunter coordinate used the most persistent one-dimensional class on three principal components, with two components as a sensitivity analysis.
PCA denotes the polar angle of the first two scores.
We used scPrisma's de novo cyclic reconstruction~\cite{{karin_scprisma_2023}} with the Torch tutorial settings (100 iterations, heuristic $\alpha$), inverted the rounded ordering and verified that it was a permutation.
Across datasets, primary readouts used equally spaced circular ranks, with midranks for ties. We repeated the comparisons using the original angular spacing. For scPrisma the output is a permutation with equal spacing by construction.
We also estimated $\alpha$ at 100 iterations, and compared 300 iterations and the NumPy implementation on smaller panels.
At least one row or column sum of the soft assignment differed from unity by more than 0.1 in {exceed}/40 large tutorial fits and {exceed_alpha}/40 matched runs with fitted $\alpha$.
We retained all valid rounded orders. The numerical discrepancies limit interpretation of the soft assignments.

We used the phase model of VeloCycle 0.1.0.5~\cite{{lederer_statistical_2024-1}} with raw counts, one harmonic, empirical gene priors, a PCA phase prior of concentration five and 5,000 stochastic variational updates. We also fitted 200 updates on the main simulated pairs.
The paired workflow receives both RNA layers. Its phase likelihood uses spliced counts.
On data without separate layers, an adapter supplied the available count matrix to this likelihood. With identical spliced data in the five small-panel fibroblast folds it {agree}.
Using the sum of the two layers instead gave rank agreement of {checks["min_proxy"]:.3f}--{checks["max_proxy"]:.3f} with the paired fit.
The recurrent model and prostate analyses therefore represent exploratory uses of a single matrix. We did not infer velocities or periods. The recurrent, small fibroblast and prostate panels have fewer than 100 genes, a setting flagged in the VeloCycle development code.
{replay}

\par\noindent\textbf{{Simulations and agreement.}}
For each draw we paired 3,000 cells from the 300-gene VeloCycle model with an independent 300-gene block. We used the lower half of the phases of a second 6,000-cell draw, randomly reassigned to the first block, to generate an open expression gradient.
For estimated angles $\hat\theta_j$ and reference phases $\theta_j$, we computed
\[
  A = \max_{{s\in\{{-1,1\}}}}
    \left|n^{{-1}}\sum_{{j=1}}^n \exp\!\left(i[\hat\theta_j-s\theta_j]\right)\right|.
\]
We applied the same rank transformation to the known phase for the primary agreement score.
For cHunter, the resultant length of the original angles exceeded 0.90 in {n1}/20 isolated cycles and {n2}/20 mixtures, indicating strong concentration.
We used 10,000 paired bootstrap resamples of independent draws for 95\% percentile intervals.
To measure leakage we predicted the unrelated gradient with a first harmonic of the inferred order in five held-out cell folds.
We also calculated distance correlation between the two-dimensional unit vectors of the inferred rank angles and the gradient using double-centered Euclidean distance matrices.
After inspecting results for 12 of 20 full-size mixtures, we counted draws in which both outcomes favored the same method. A difference within \(10^{{-12}}\) of zero on either outcome counted as a tie.
A separate set of 20 recurrent 40-gene simulations used complete periods between successive peaks of the first noiseless transcript after time 4. We compared cell ranks and fitted gene peak ranks with their respective references.

Reduced panels used 600 cells and 150 genes per block. We included the open gradient alone and independently shuffled genes as controls.
For the diameter-normalized persistence score, we compared each observed panel to 99 independent within-gene shuffles and included the observed statistic in the upper-tail count.
After inspecting these reduced tests, we repeated this diagnostic at full size.
In reduced mixtures we also measured how well ridge regression could predict the true gradient and phase components after scPrisma filtering or after subtracting a harmonic fit along each inferred order.

\par\noindent\textbf{{Cultured fibroblasts.}}
We used the {cap["cells"]:,} untreated dermal fibroblasts distributed with VeloCycle (GSE167209). The source analysis already excluded noncycling cells using the original annotations~\cite{{capolupo_sphingolipids_2022,lederer_statistical_2024-1}}. The test concerns order within that population.
We required spliced detection in at least {int(cap["cells"] * 0.10)} cells and mean spliced and unspliced counts above 0.3 and 0.1, respectively. This retained {cap["large_eligible"]} genes from the large VeloCycle panel before exclusions for prediction and orientation.
We partitioned 73 eligible markers into five folds stratified by S and G2/M phase.
In each fold, held-out genes and eight separate orientation genes were excluded from phase fitting, depth estimation and priors.
The small panel used the remaining eligible markers, with {observed_range(small.cells)} cells and {observed_range(small.genes)} training genes. The large panel used {observed_range(large.cells)} cells and {observed_range(large.genes)} genes.
We initialized VeloCycle's PCA phase prior with the remaining training markers present in the corresponding panel.
For each withheld gene, we calculated one minus the ratio of prediction errors (sums of squared residuals) with and without a first harmonic of phase added to an intercept and log-depth model. Five cell folds cross-validated only the readout regression.
Adjusting also for barcode prefix gave small-panel median gains of {sensitivity}.
We chose the direction in which the G2/M anchor peak followed the S anchor peak over the shorter arc and took the signed principal angle of the spliced peak minus the unspliced peak.
Marker distributions describe the measured gene panel and do not represent independent experimental replicates.
We did not use perturbation identity or a score computed from training genes as a reference phase.

\par\noindent\textbf{{Prostate chronology.}}
We matched raw UMIs and annotations from GSE146811 by cell identifier.
Of {meta["l1_all"]:,} annotated L1 cells, {meta["l1_selected"]:,} belonged to the two intact libraries and the two libraries at each of ten subsequent stages. Requiring at least 200 detected genes retained {meta["l1_after_qc"]:,}.
Of 100 Hallmark androgen-response genes, {meta["mapped"]} had a mapped mouse symbol and {meta["mapped"] - len(meta["absent"])} were in the matrix.
We drew 50 cells without replacement per library in each of 20 draws and randomly shuffled cells before fitting. Common panel filtering retained {observed_range(mouse.cells)} cells and {observed_range(mouse.genes)} genes per main fit.
The experimental stages were intact, days 1, 7, 14 and 28 after castration, and days 1, 2, 3, 7, 14 and 28 after androgen add-back.
For each fit, we computed each stage's circular mean after ranking the cells together, then calculated the fraction of the 165 triples of stage mean directions in chronological circular order, allowing one reversal for the entire fit and counting ties as one half.
We averaged over fits, then compared the statistic with 19,999 random assignments of whole-stage labels shared across fits, repeating the reversal choice. Upper-tail $P$ values included the observed assignment. We applied Holm correction across the four primary tests and checked all $10!/2$ distinct circular assignments.
We examined each library series separately, used 1,000 within-library bootstrap samples conditional on fitted phases, and assessed refitting stability in overlapping cells.
We mapped PC1 and diffusion pseudotime ranks to a circle solely for the triplet comparison.
For diffusion pseudotime, we used ten principal components, a 30-neighbor graph and ten diffusion components. We chose the cell farthest from the mean along the first nontrivial diffusion component as the root.
For circular estimators we subtracted the intact-to-regeneration day 28 angular distance from the intact-to-castration day 28 distance, repeating both chronology and distance contrasts at the original spacing.
Repeated subsamples of the same libraries measure stability. They do not provide biological replication.

\par\noindent\textbf{{Sensitivity to luminal subtype composition.}}
To sample all three luminal subtypes with minimal changes to the selected cells, we drew the number of L2 and L3 cells jointly from the hypergeometric distribution for each library, using the eligible subtype counts and a sample size of 50.
We replaced this number of uniformly chosen L1 cells with a uniform sample without replacement from L2 and L3.
This gives a simple random sample of the combined pool in each library, paired with the original L1 draw. Shared cells kept their positions. We used the same fitting seeds and candidate panels.
The detection threshold retained one additional gene (\textit{{Mak}}) in one main-panel pooled draw. All other paired fits had identical retained features.
We also calculated triplet scores on shared L1 cells, preserving each full fit's rank spacing, and compared their orders after reranking those shared cells.
This exploratory check was outside the primary family of four tests."""


CAPTIONS = {
    "sim": (
        "simulation",
        r"""\textbf{Recovery, leakage and controls in simulations.}
(A) Agreement with true cell order for isolated and mixed processes.
(B) Gain from predicting the independent gradient with a harmonic of inferred order.
(C) Rank agreement and agreement using original angle spacing in mixtures. The dashed line marks equality.
(D) Order of cells and gene peaks in the recurrent transcription model.
(E) Frequency of nominally significant persistence scores against 99 within-gene shuffles, using 600 cells and 150 genes per block or 3,000 cells and 300 genes per block. We added the full-size diagnostic after inspecting the reduced controls.
(F) In reduced mixtures, predictability of gradient and cycle after scPrisma filtering or subtracting a fitted harmonic along each order.
Small points in A--D denote individual draws. In A, B, D and F, symbols and lines show means and 95\% bootstrap intervals over 20 draws.""",
    ),
    "cap": (
        "fibroblasts",
        r"""\textbf{Independent marker readouts in human dermal fibroblasts.}
(A, B) Fractional reduction in held-out squared error for 73 spliced marker genes, comparing a depth baseline to a model that adds the inferred order from a small or large training panel.
(C, D) Signed difference in fitted peak position for spliced and unspliced RNA of the same withheld genes. Positive values indicate a later spliced peak in the direction specified by eight separate anchor genes. Each small point is a gene. Large points and lines indicate medians and interquartile ranges. The angular differences are measured in radians and have no time calibration.""",
    ),
    "prostate": (
        "regeneration",
        r"""\textbf{Ordering an intervention sequence in mouse prostate.}
(A) Distributions of L1 cell ranks in the first balanced draw. All panels use circular ranks. We centered the intact mean and selected one orientation per method for display. Curves use a von Mises kernel with concentration 8 and common scaling. C and R indicate days after castration and androgen add-back.
(B) Fraction of chronologically ordered stage triplets. Open diamonds indicate mean agreement after whole-stage relabeling. PC1 and diffusion pseudotime serve as linear baselines.
(C) Positive values indicate that the late regeneration mean direction is closer to intact than the late castration mean. In B and C, small points, large points and lines denote individual subsamples, means and ranges.
(D) Within-stage mean resultant length. Points show means and bars show interquartile ranges over 20 subsamples. Values near zero indicate that a mean direction may be unstable.""",
    ),
    "composition": (
        "composition",
        r"""\textbf{Prostate ordering after including luminal subtypes L2 and L3.}
(A) The bars show the mean fractions of L2 and L3 in the balanced samples of 100 cells per stage.
Diamonds show the combined fraction among eligible cells before library balancing.
C and R indicate days after castration and androgen add-back.
(B, C) Differences in stage triplet agreement based on circular ranks between orders fitted to all three subtypes and to L1 alone on the main and historical androgen-response panels.
Points denote the 20 paired changes. Large symbols and bars indicate their mean and range.
Positive values indicate greater chronology agreement when including L2 and L3.""",
    ),
}


def figures():
    blocks = []
    for key, (name, caption) in CAPTIONS.items():
        blocks.append(rf"""\clearpage
\begingroup
\ifdefined\nolinenumbers\nolinenumbers\fi
\ifdefined\setstretch\setstretch{{1.05}}\fi
\refstepcounter{{figure}}\label{{fig:bench-{key}}}
\noindent\makebox[\linewidth][c]{{\includegraphics[width=\linewidth,height=0.63\textheight,keepaspectratio]{{figures/{name}.pdf}}}}
\par\smallskip
\noindent\small\textbf{{Figure~\thefigure.}} {caption}
\par\endgroup
\clearpage""")
    return "\n\n".join(blocks)


def render(e, directory):
    from .audit import expected
    from .run import GROUPS, tasks

    fits = e.tables["fits"]
    planned = {(t, m) for g in GROUPS for t in tasks(g) for m in expected(t)}
    if len(fits) != len(planned) or set(zip(fits.task, fits.method)) != planned or not (fits.status == "ok").all():
        raise ValueError("Review any missing or failed fits explicitly before writing the paper")
    for m in CORE:
        if e.stage(m).draws != 20 or e.stage(m).permutations != 19999 or not np.isfinite(e.stage(m).holm_4):
            raise ValueError("Incomplete stage inference")
        for p in ("cap", "cap_large"):
            if e.markers(m, p)["n"] != 73:
                raise ValueError("Incomplete marker panel")
    if len(e.tables["ring_tests"]) != 160:
        raise ValueError("Incomplete controls")
    if e.exchanges()["fits"] != 200 or e.exchanges()["completed"] != 200 or len(e.tables["luminal_paired"]) != 240:
        raise ValueError("Incomplete composition sensitivity")
    sections = {
        "table": table(e),
        "results-sim": simulation(e),
        "results-cap": fibroblasts(e),
        "results-prostate": prostate(e) + "\n\n" + composition(e),
        "methods": methods(e),
        "figures": figures(),
    }
    directory.mkdir(exist_ok=True, parents=True)
    for key, content in sections.items():
        if any(x in content.lower().split() for x in ("nan", "inf", "none.")):
            raise ValueError("Invalid text " + key)
        (directory / (key + ".tex")).write_text(
            "% Generated by python -m benchmarks.paper from the released results.\n" + content.strip() + "\n"
        )


if __name__ == "__main__":
    render(Evidence(OUT), PAPER)
