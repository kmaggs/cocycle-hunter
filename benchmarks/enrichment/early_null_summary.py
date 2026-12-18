"""Summarise the prespecified 99 permutations and retain the matched comparisons."""

import numpy as np
import pandas as pd

from ..statistics import diameter_score, holm
from ..storage import save_npz, sha256
from .coverage import require
from .early_hvg import measure
from .early_null import CACHE, OUT, SIZES, SOURCE, STATES, B, N


def metrics(h, diameter):
    life = h[:, 1] - h[:, 0]
    require(np.isfinite(h).all() and (life > 0).all(), "Invalid H1 lifetimes")
    i = np.argmax(life) if len(life) else None
    return {
        "diameter": diameter,
        "ring": diameter_score(life, diameter),
        "intervals": len(life),
        "birth": h[i, 0] if len(life) else np.nan,
        "death": h[i, 1] if len(life) else np.nan,
        "longest": life.max(initial=0.0),
        "second": np.sort(life)[-2] if len(life) > 1 else 0.0,
    }


def collect():
    rows = []
    diagrams = {}
    digest = sha256(OUT / "draws.npz")
    with np.load(OUT / "draws.npz") as d, np.load(SOURCE / "geometry.npz") as original:
        mean, det, genes = d["mean"], d["detection"], d["genes"]
        for name, size in SIZES.items():
            lists = d[name]
            require(lists.shape == (B + 1, size), "Missing draws")
            np.testing.assert_array_equal(genes[lists[0]], original[name + "_genes"])
            for i, cols in enumerate(lists):
                row = {
                    "panel": name,
                    "draw": i,
                    "genes": size,
                    "overlap": int(np.isin(cols, lists[0]).sum()),
                    "mean_log": mean[cols].mean(),
                    "detection": det[cols].mean(),
                }
                with np.load(CACHE / f"{name}_{i:03d}.npz") as z:
                    require(z["design"].item() == digest, "Stale results")
                    np.testing.assert_array_equal(z["cols"], cols)
                    for state in STATES:
                        x = z[state]
                        require(x.shape == (N, 3) and np.isfinite(x).all(), "Bad cloud")
                        h = z[state + "_h"]
                        if i == 0:
                            np.testing.assert_array_equal(h, original[name + "_full_" + state + "_h"])
                            np.testing.assert_array_equal(x, original[name + "_full_" + state])
                        stats = metrics(h, float(z[state + "_diameter"]))
                        require(stats["ring"] == float(z[state + "_score"]), "Score drift")
                        row.update({state + "_" + k: v for k, v in stats.items()})
                        packed = h.astype(np.float32)
                        np.testing.assert_array_equal(packed, h)
                        diagrams[f"{name}_{i:03d}_{state}"] = packed
                row["gain"] = row["after_ring"] - row["before_ring"]
                rows.append(row)
    save_npz(OUT / "intervals.npz", **diagrams)
    return pd.DataFrame(rows)


def summarize(scores):
    rows = []
    require(len(scores) == len(SIZES) * (B + 1), "Unexpected trial count")
    for name in SIZES:
        frame = scores[scores.panel == name].set_index("draw").sort_index()
        require(np.array_equal(frame.index, np.arange(B + 1)), "Incomplete trial")
        observed = frame.loc[0]
        null = frame.loc[1:]
        row = {"panel": name, "genes": SIZES[name], "draws": B}
        for term in ["after_ring", "before_ring", "gain", "mean_log", "detection", "overlap"]:
            value = observed[term]
            reference = null[term].to_numpy()
            require(np.isfinite(reference).all() and np.isfinite(value), "Nonfinite comparison")
            row[term] = value
            row[term + "_null_median"] = np.median(reference)
            if term in ("after_ring", "before_ring", "gain"):
                row[term + "_null_ge"] = int((reference >= value).sum())
                row[term + "_null_max"] = reference.max()
        row["p"] = (1 + row["after_ring_null_ge"]) / (B + 1)
        rows.append(row)
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table.p)
    return table


def save_examples(scores):
    """The median and maximum post-smoothing controls are chosen by rank alone."""
    examples = {}
    for name in SIZES:
        controls = scores[(scores.panel == name) & (scores.draw > 0)].sort_values(["after_ring", "draw"])
        for label, index in [("median", B // 2), ("max", -1)]:
            draw = int(controls.iloc[index].draw)
            with np.load(CACHE / f"{name}_{draw:03d}.npz") as fit:
                key = f"{name}_{label}"
                examples[key + "_draw"] = np.array(draw)
                for state in STATES:
                    examples[key + "_" + state] = fit[state]
                # Trace the leading interval only for the displayed smoothed examples.
                h, trace, stats = measure(fit["after"])
                np.testing.assert_array_equal(h, fit["after_h"])
                require(stats["ring"] == float(fit["after_score"]), "Changed example score")
                examples[key + "_trace"] = trace
    save_npz(OUT / "examples.npz", **examples)


def main():
    scores = collect()
    summary = summarize(scores)
    scores.to_csv(OUT / "scores.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    save_examples(scores)
    print(summary.set_index("panel").T.to_string())


if __name__ == "__main__":
    main()
