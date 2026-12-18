"""Show the paired 600-cell fit at typical and low phase agreement, using all cells."""

import numpy as np

from ..phase_metrics import circular_agreement
from ..storage import sha256
from . import confirmation as c
from . import fresh, ring, tables
from .gallery import draw_plate
from .records import require, verify_scores
from .ring_view import plate


def example(seed, panel, tag):
    methods = ("base", c.ADJUST, c.MEAN, c.STRONG)
    with np.load(fresh.ARCHIVE / f"{seed}.npz") as src:
        true = src["true"].astype(float)
    results = []
    for m in methods:
        file = c.path_for(seed, panel, m)
        with np.load(file) as src, np.load(c.ANGLES / file.name) as f:
            require(f["source"].item() == sha256(file), m)
            scores, h = verify_scores(src, ring.N + 1)
            a = f["phase"]
            results.append(
                (
                    {"phase": a, "h1": h, "xyz": src["xyz"]},
                    {"native": circular_agreement(a, true, ranks=False), "p": ring.pvalue(scores)},
                )
            )
    title = "Cycle + gradient" if panel == "mixed" else "Isolated cycle"
    genes = "150 cyclic + 150 gradient genes" if panel == "mixed" else "150 cyclic genes"
    draw_plate(
        results, methods, true, tag, f"{title}    /    {seed}", f"{genes}    ·    600 cells    ·    All cells shown"
    )


def generate():
    raw = tables.read("phase_by_draw.csv")
    records = tables.read("ring_by_draw.csv")
    result = []
    for panel in ("cycle", "mixed"):
        subset = {
            int(r["seed"]): float(r["native"])
            for r in raw
            if r["split"] == "confirmation" and r["panel"] == panel and r["method"] == c.STRONG
        }
        require(subset.keys() == set(fresh.DRAWS), panel)
        median = np.median(list(subset.values()))
        for kind, seed in (
            ("typical", min(subset, key=lambda s: (abs(subset[s] - median), s))),
            ("weakest", min(subset, key=lambda s: (subset[s], s))),
        ):
            example(seed, panel, f"confirmation-{panel}-{kind}")
            result.append({"panel": panel, "criterion": kind, "seed": seed, "native": subset[seed]})
            if panel == "mixed" and kind == "typical":
                plate(seed, f"ring-{seed}")
    example(22001, "mixed", "initial-600-mixed")
    calls = {
        (int(r["seed"]), r["panel"]): bool(int(r["positive"]))
        for r in records
        if r["split"] == "confirmation" and r["method"] == c.STRONG
    }
    clean = [s for s in fresh.DRAWS if all(calls[s, g] == (g in ("cycle", "mixed")) for g in fresh.PANELS)]
    if clean:
        first = min(clean)
        plate(
            first, f"ring-{first}", caption=f"Draw {first}   /   First with all five decisions correct after smoothing"
        )
        example(first, "mixed", "confirmation-mixed-example")
    tables.write(
        "ring_examples.csv",
        [
            {"seed": s, "all_five_correct": int(s in clean), "first_correct": int(bool(clean) and s == min(clean))}
            for s in fresh.DRAWS
        ],
    )
    # Intentionally include poor fits and a false call if present.
    negatives = [
        int(r["seed"])
        for r in records
        if r["panel"] == "arc" and r["method"] == c.STRONG and r["split"] == "confirmation" and int(r["positive"])
    ]
    for seed in [19001, 22001] + ([min(negatives)] if negatives else []):
        plate(seed, f"ring-{seed}")
    tables.write("illustrations_600.csv", result)


if __name__ == "__main__":
    generate()
