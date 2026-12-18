"""Fit the same two projected-angle baselines to every 150-gene and mixed panel."""

from ..embedding import arc90
from ..phase_metrics import circular_agreement, harmonic_gain, rank_phase
from ..projection import polar
from ..storage import save_npz, sha256, write_json
from .data import CHECK, DEVELOP, checksum, counts, gradient, truth
from .generate import EVALUATION
from .geometry import prepare
from .run import path_for


def compute(seed, condition, method):
    n = 150 if condition == "cycle" else 300
    x = counts(seed, condition)[:, :n].copy()
    coords, _ = prepare(x, method)
    phase = polar(coords)
    thetas = truth(seed)
    path = path_for(seed, condition, "polar_" + method)
    save_npz(path, xyz=coords, phase=phase)
    meta = {
        "condition": condition,
        "method": "polar_" + method,
        "index": 0,
        "seed": seed,
        "native": circular_agreement(phase, thetas, ranks=False),
        "rank": circular_agreement(phase, thetas),
        "genes": n,
        "arc90": arc90(phase),
        "sha256": sha256(path),
        "source": checksum(x),
    }
    if condition == "mixed":
        grad, folds = gradient(seed)
        meta["leakage"] = harmonic_gain(rank_phase(phase), grad, folds)
        meta["leakage_native"] = harmonic_gain(phase, grad, folds)
    write_json(path.with_suffix(".json"), meta)


if __name__ == "__main__":
    for seed in (DEVELOP,) + CHECK + EVALUATION:
        for group in ["cycle", "mixed"]:
            for method in ["base", "gene_robustnb"]:
                compute(seed, group, method)
        print("Checked", seed, flush=True)
