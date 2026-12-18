"""Run only the independent 600-cell benchmark, without old project data or biological samples."""

import argparse
from pathlib import Path

from . import confirmation, fresh, records, tables
from .records import require

LABELS = {
    "shuffle": "Shuffled expression",
    "arc": "Open gradient",
    "gradient_noise": "Gradient + shuffled genes",
    "cycle": "Genuine cycle",
    "mixed": "Cycle + gradient",
}
COLUMNS = {"base": "Original", confirmation.STRONG: "Adjusted + local PCA"}


def manuscript(rows, path):
    """Short LaTeX table using only standard LaTeX commands."""
    data = {(r["method"], r["panel"]): r for r in rows if r["split"] == "confirmation"}
    lines = []
    for kind, name in LABELS.items():
        fields = [name]
        for m in COLUMNS:
            entry = data[m, kind]
            require(int(entry["draws"]) == len(fresh.DRAWS), "Missing confirmations")
            fields.append(f"{entry['calls']}/{entry['draws']}")
        lines.append(" & ".join(fields) + r" \\")
    table = (
        r"""\begin{table}[htbp]
\centering
\caption{\textbf{Ring detection in simulated expression by cHunter.}}
\label{tab:chunter-ring-detection}
\par\smallskip
\begingroup\small
\renewcommand{\arraystretch}{1.22}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrr}
\hline
Simulated geometry & Original & Adjusted + local PCA \\
\hline
"""
        + "\n".join(lines)
        + r"""
\hline
\end{tabular}
\par\smallskip
\begin{minipage}{\linewidth}\raggedright\small
Each entry counts detections in 100 new draws of 600 cells. Each component contributed 150 spliced genes. The first three rows contain no cycle.
Both pipelines used the same cells, genes and shuffles, with settings fixed on earlier simulations.
We took three principal components of log-normalized counts (original) or negative binomial residuals (adjusted). For the adjusted method we then smoothed perpendicular to the leading local direction over six half steps with 60 neighbours.
We refitted each pipeline after independently permuting cells within each gene. A ring was detected if at most four of the 99 shuffles matched or exceeded the observed diameter-normalized persistence score ($p\leq 0.05$).
\end{minipage}
\endgroup
\end{table}
"""
    )
    Path(path).write_text(table)
    return lines


def export():
    result, scores = tables.calls(records.fresh_records())
    require(len(result) == len(fresh.DRAWS) * len(fresh.PANELS) * len(confirmation.METHODS), "Incomplete data")
    summary = list(tables.ring_summaries(result))
    destination = "independent/"
    for name, rows in [
        ("calls.csv", result),
        ("rates.csv", summary),
        ("differences.csv", tables.ring_pairs(result)),
        ("permutation_scores.csv.gz", scores),
    ]:
        tables.write(destination + name, rows)
    lines = manuscript(summary, tables.OUT / destination / "ring-detection.tex")
    print("Simulated geometry | Original | Adjusted + local PCA")
    print("\n".join(line.replace("&", "|")[:-3] for line in lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", choices=["generate", "permutations", "phases", "export", "all"])
    for part in parser.parse_args().parts:
        if part in ("all", "generate"):
            for seed in fresh.DRAWS:
                fresh.generate(seed)
        if part in ("all", "permutations"):
            confirmation.run("permutations")
        if part in ("all", "phases"):
            confirmation.run("phases")
        if part in ("all", "export"):
            export()


if __name__ == "__main__":
    main()
