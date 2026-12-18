"""Use first, near-median and weakest draws, with deterministic tie breaking."""

import argparse

import numpy as np

from .data import CHECK, DEVELOP
from .gallery import FOLDER, plate, read
from .generate import EVALUATION
from .jobs import DIFFUSION, PRIMARY, STRONG
from .mixed_view import mixed_plate
from .tables import write


def chosen(seeds, method, panel):
    scores = {seed: read(seed, method, panel)[1]["native"] for seed in seeds}
    median = np.median(list(scores.values()))
    return {
        "typical": min(seeds, key=lambda s: (abs(scores[s] - median), s)),
        "weakest": min(seeds, key=lambda s: (scores[s], s)),
    }


def select(internal_only=False):
    for tag, panel, method, seeds in (
        ("internal", "cycle", PRIMARY, CHECK),
        ("internal", "mixed", DIFFUSION, CHECK),
        ("evaluation", "cycle", PRIMARY, EVALUATION),
        ("evaluation", "mixed", DIFFUSION, EVALUATION),
    ):
        if internal_only and tag != "internal":
            continue
        for kind, seed in chosen(seeds, method, panel).items():
            yield {
                "split": tag,
                "panel": panel,
                "criterion": kind,
                "method": method,
                "seed": seed,
                "native": read(seed, method, panel)[1]["native"],
            }


def render(internal_only=False):
    FOLDER.mkdir(exist_ok=True, parents=True)
    rows = list(select(internal_only))
    if not internal_only:
        write("illustrations.csv", rows)
    plate(DEVELOP, "development")
    for example in rows:
        seed = example["seed"]
        group = example["split"]
        panel = example["panel"]
        tag = f"{group}-{panel}-{example['criterion']}"
        print(tag, seed, flush=True)
        if panel == "cycle":
            columns = (
                ["base", "gene_robustnb", PRIMARY, DIFFUSION]
                if group == "internal"
                else ["base", PRIMARY, STRONG, DIFFUSION]
            )
            plate(seed, tag, columns)
        else:
            mixed_plate(seed, tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--internal", action="store_true")
    render(p.parse_args().internal)
