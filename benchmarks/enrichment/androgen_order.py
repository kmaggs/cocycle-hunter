"""Audit tied stage-order scores by independently sorting the exported cell coordinates."""

from hashlib import sha256
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..regeneration import STAGES
from .androgen_stages import OUT
from .androgen_views import DIR, NAMES
from .coverage import require
from .cycle_plot import INK, SUB
from .early_hvg_plot import LINE

TRIPLES = list(combinations(range(11), 3))


def wrong(sequence):
    pos = np.argsort(sequence)
    return [i for i, (a, b, c) in enumerate(TRIPLES) if (pos[b] - pos[a]) % 11 > (pos[c] - pos[a]) % 11]


def recount(group, scale):
    valid = group[group.supported]
    v = valid.coordinate.to_numpy()
    if scale == "rank":
        v = (rankdata(v) - 1) / len(v)
    angle = 2 * np.pi * v
    table = (
        pd.DataFrame({"stage": valid.stage.to_numpy(), "x": np.cos(angle), "y": np.sin(angle)}).groupby("stage").mean()
    )
    phi = np.arctan2(table.y.to_numpy(), table.x.to_numpy())
    order = np.argsort((phi - phi[0]) % (2 * np.pi))
    require(len(order) == 11 and order[0] == 0, "Missing stages")
    delta = np.diff(np.r_[np.sort(phi), np.min(phi) + 2 * np.pi])
    require(np.min(delta) > 1e-10, "Tied stages need half credit")
    reversed_order = np.r_[0, order[:0:-1]]
    best = min([order, reversed_order], key=lambda seq: len(wrong(seq)))
    errors = wrong(best)
    return {
        "sequence": " ".join(STAGES[i] for i in best),
        "correct": 165 - len(errors),
        "wrong_triples": " ".join("/".join(STAGES[k] for k in TRIPLES[i]) for i in errors),
    }


def audit():
    index = ["genes", "cells", "draw", "pipeline"]
    data = pd.read_csv(OUT / "cells.csv.gz", float_precision="round_trip")
    expected = pd.read_csv(OUT / "observed.csv").set_index(index)
    records = []
    ids = set()
    for k, group in data.groupby(index):
        # Fingerprint the actual cell rows and values in this one fit.
        digest = sha256(group[["row", "coordinate"]].to_numpy(dtype="<f8").tobytes()).hexdigest()
        require(digest not in ids, "Duplicated coordinates")
        ids.add(digest)
        for kind in ["native", "rank"]:
            detail = recount(group, kind)
            np.testing.assert_allclose(detail["correct"] / 165, expected.at[k, kind], atol=1e-12)
            records.append({**dict(zip(index, k, strict=True)), "scale": kind, "coordinate_sha256": digest, **detail})
    require(len(ids) == 72, "Incomplete fit audit")
    df = pd.DataFrame(records)
    df.to_csv(OUT / "order_audit.csv", index=False)
    return df


def chart(frame):
    f = frame[(frame.scale == "native") & (frame.genes == 29) & (frame.pipeline != "log")].copy()
    f["method"] = f.pipeline.map({"local": 0, "magic": 1, "both": 2})
    f = f.sort_values(["cells", "draw", "method"])
    counts = f.groupby(["correct", "sequence"]).size()
    print(counts.to_string())
    width = 13.1
    fig = plt.figure(figsize=(width, 11.5), facecolor="white")
    fig.text(0.032, 0.949, "Why the 29-gene stage-order scores repeat", color=INK, fontsize=20, weight="bold")
    fig.text(
        0.033,
        0.913,
        "Stages sorted by their circular means, starting at intact. C = castration day. R = regeneration day.",
        color=SUB,
        fontsize=11.5,
    )
    fig.text(
        0.033,
        0.881,
        "The two common reversals are highlighted. Each adjacent swap changes nine of the 165 stage triples.",
        color=SUB,
        fontsize=11,
    )
    ax = fig.add_axes([0.027, 0.078, 0.94, 0.772])
    ax.set(xlim=(-6, 12.9), ylim=(-1, 28.25))
    ax.axis("off")

    def label(x, y, text, col=INK, bold=False, ha="center", size=10):
        ax.text(x, y, text, va="center", ha=ha, color=col, fontsize=size, weight="bold" if bold else "normal")

    for x, name in [
        (-5.39, "Cells"),
        (-4.06, "Draw"),
        (-2.08, "Preprocessing"),
        (5, "Collection order"),
        (11.93, "Correct triples"),
    ]:
        label(x, 27.85, name, INK, True, size=10.5)
    for i, t in enumerate(STAGES):
        label(i, 26.96, t, INK, True)
    for i, row in enumerate(f.itertuples()):
        y = 25.72 - i
        if i % 3 == 0:
            ax.axhline(
                y + 0.55,
                color="#a8bfce" if i % 9 == 0 else LINE,
                lw=1.2 if i % 9 == 0 else 0.8,
                xmin=0 if i % 9 == 0 else 0.08,
            )
            label(-4.06, y - 1, str(row.draw - 49000), SUB)
        if i % 9 == 0:
            label(-5.39, y - 4, f"{row.cells:,}", INK, True)
        label(-3.44, y, NAMES[row.pipeline], SUB, ha="left", size=10.1)
        stages = row.sequence.split()
        for j, name in enumerate(stages):
            col = SUB
            if name in ("C1", "C7") and stages.index("C7") < stages.index("C1"):
                col = "#994904"
            if (
                name in ("Intact", "R28", "R14")
                and (name == "Intact" or j < stages.index("C7"))
                and stages.index("R28") < stages.index("C7")
            ):
                col = "#006c72"
            if col != SUB:
                ax.add_patch(
                    plt.Rectangle(
                        (j - 0.47, y - 0.365), 0.94, 0.73, fc="#fff1da" if col == "#994904" else "#e1f3f1", ec="none"
                    )
                )
            label(j, y, name, col, col != SUB)
        label(11.92, y, f"{row.correct} / 165", INK, True)
    fig.text(
        0.032,
        0.055,
        "Each row uses one orientation for the whole fit. Because 0 and 1 meet, R28 can sit close to intact on either side of the join.",
        color=SUB,
        fontsize=10.6,
    )
    fig.text(
        0.032,
        0.026,
        "This count uses the original fitted angle. Differences in angular spacing and within-stage spread are invisible to the ordering score.",
        color=SUB,
        fontsize=10.6,
    )
    fig.savefig(DIR / "order-audit.png", dpi=158)
    plt.close(fig)


if __name__ == "__main__":
    chart(audit())
