"""Independent full-shuffle replay with Ripser, bypassing the optimized joint fitting path."""

import numpy as np
from ripser import ripser
from scipy.spatial.distance import pdist

from ..statistics import diameter_score
from . import confirmation, fresh, ring
from .geometry import prepare
from .tables import write


def run():
    seed = fresh.DRAWS[0]
    rows = []
    with np.load(fresh.ARCHIVE / f"{seed}.npz") as sample:
        for panel in ("mixed", "gradient_noise"):
            for method in confirmation.METHODS:
                stream = [84231, seed, fresh.PANELS.index(panel)]
                rng = np.random.default_rng(stream)
                counts = sample[panel]
                scores = []
                with np.load(confirmation.path_for(seed, panel, method)) as source:
                    offsets = source["offsets"]
                    all_pairs = source["h1"]
                    for j in range(ring.N + 1):
                        a = counts if j == 0 else rng.permuted(counts, axis=0)
                        coords, _ = prepare(a, method)
                        pairs = ripser(coords, coeff=3, maxdim=1)["dgms"][1]
                        np.testing.assert_array_equal(
                            pairs[np.lexsort(pairs.T)], all_pairs[offsets[j] : offsets[j + 1]]
                        )
                        scores.append(diameter_score(pairs[:, 1] - pairs[:, 0], pdist(coords).max()))
                    np.testing.assert_array_equal(scores, source["scores"])
                rows.append(
                    {
                        "seed": seed,
                        "panel": panel,
                        "method": method,
                        "diagrams_matched": len(scores),
                        "p": ring.pvalue(np.array(scores)),
                    }
                )
                print("Replayed", rows[-1], flush=True)
    write("ripser_replay.csv", rows)


if __name__ == "__main__":
    run()
