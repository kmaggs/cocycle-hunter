"""Fixed batches. Multiple low-priority workers can share the same queue using one lock per fit."""

import argparse

from filelock import FileLock, Timeout

from .data import CHECK, DEVELOP
from .generate import CALIBRATION, EVALUATION
from .run import path_for, task

PRIMARY = "gene_robustnb_normal_150_3"
PLANE = "gene_robustnb_plane_150_3"
DIFFUSION = "gene_robustnb_diff_binary_100_8_24"
STRONG = "gene_robustnb_normal_300_6"
MEAN = "gene_robustnb_mean_150_3"
ISOLATED = ("base", PRIMARY, DIFFUSION, STRONG)
MIXED = ("base", PRIMARY, PLANE, DIFFUSION)
FIRST3 = DIFFUSION + "_first3"
CHECKS = ("gene_robustnb", MEAN, FIRST3)
NEGATIVES = ("arc", "shuffle")


def jobs(group):
    if group == "mixed":
        for seed in CHECK:
            for method in MIXED:
                yield seed, "mixed", method
    elif group == "additional":
        for condition in NEGATIVES:
            yield DEVELOP, condition, STRONG
        for condition in ["transfer", "arc", "shuffle"]:
            yield DEVELOP, condition, "global_10_3_20"
        for m in ("gene_robustnb_dtm_15", "gene_robustnb_dtm_55", "diff_adaptive_55_8_24", "diff_density_55_8_24"):
            yield DEVELOP, "cycle", m
    elif group == "calibrate":
        for seed in CALIBRATION:
            for condition in NEGATIVES:
                for method in ISOLATED:
                    yield seed, condition, method
    elif group == "diagnostics":
        for seed in EVALUATION:
            for condition in ("cycle", "mixed"):
                for method in CHECKS:
                    yield seed, condition, method
    elif group == "test":
        for seed in EVALUATION:
            for condition in ("cycle", "arc", "shuffle", "mixed"):
                for method in MIXED if condition == "mixed" else ISOLATED:
                    yield seed, condition, method
    else:
        raise ValueError(group)


def run(groups):
    for group in groups:
        for seed, condition, method in jobs(group):
            path = path_for(seed, condition, method)
            if path.with_suffix(".json").is_file():
                continue
            path.parent.mkdir(exist_ok=True, parents=True)
            try:
                with FileLock(str(path.with_suffix(".lock")), timeout=0):
                    if not path.with_suffix(".json").is_file():
                        print("Fitting", seed, condition, method, flush=True)
                        task(seed, condition, method)
            except Timeout:
                continue


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", choices=["mixed", "additional", "calibrate", "test", "diagnostics"])
    run(parser.parse_args().groups)
