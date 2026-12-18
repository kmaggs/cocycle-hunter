"""Complete manifest of attempted 3,000-cell fits, including the exploratory screen."""

import csv
from pathlib import Path

from .data import CHECK, DEVELOP
from .generate import EVALUATION
from .jobs import DIFFUSION, MEAN, NEGATIVES, PRIMARY, STRONG, jobs
from .run import task

DIRECT = ("polar_base", "polar_gene_robustnb")
INTERNAL = ("base", "normal_150_3", "gene_robustnb", MEAN, PRIMARY, DIFFUSION)


def exploratory():
    with Path(__file__).with_name("screening.tsv").open() as src:
        for row in csv.DictReader(src, delimiter="\t"):
            yield DEVELOP, row["condition"], row["method"]


def internal():
    for seed in CHECK:
        for method in INTERNAL:
            yield seed, "cycle", method
        for group in NEGATIVES:
            for method in ("base", PRIMARY, DIFFUSION):
                yield seed, group, method
    yield from jobs("mixed")


def scheduled():
    yield from exploratory()
    yield from internal()
    yield from jobs("calibrate")
    yield from jobs("test")
    yield from jobs("diagnostics")
    for seed in EVALUATION:
        yield seed, "mixed", STRONG
    for seed in (DEVELOP,) + CHECK + EVALUATION:
        for condition in ("cycle", "mixed"):
            for method in DIRECT:
                yield seed, condition, method


if __name__ == "__main__":
    for row in (*exploratory(), *internal()):
        task(*row)
