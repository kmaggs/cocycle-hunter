"""Small paired PC1–2 vs PC1–3 androgen pilot. Use existing expression PCs and only the observed pathway."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from ..pilot150.low_memory import intervals
from ..statistics import diameter_score
from ..storage import save_npz
from .androgen import DRAWS
from .androgen_phase import key_for, recover
from .androgen_readout import chronology
from .androgen_single import DESIGN
from .androgen_single_views import INPUTS
from .ties import move

N = 1100
OUT = DESIGN.parent.parent / "two-pcs"


def fit():
    records = []
    data = {}
    with np.load(DESIGN) as g:
        stages, libs = g["stage"][:, :N], g["library"][:, :N]
    for label, study in INPUTS:
        with np.load(study.out / "geometry.npz") as src:
            for j, d in enumerate(DRAWS):
                k = key_for(93, d, N, "log")
                post = key_for(93, d, N, "local")
                full = src[k + "_xyz"]
                np.testing.assert_array_equal(np.bincount(2 * stages[j] + libs[j] - 1), np.full(22, 50))
                for dims in (2, 3):
                    row = {"input": label, "draw": d, "pcs": dims}
                    raw = full[:, :dims].copy()
                    xyz = move(raw, 110, 6)
                    if dims == 3:
                        np.testing.assert_allclose(xyz, src[post + "_xyz"], rtol=1e-12, atol=1e-12)
                    for state, cloud, tag in [("before", raw, k), ("after", xyz, post)]:
                        dist = pdist(cloud)
                        h = intervals(squareform(dist.astype(np.float32)))[0] if dims == 2 else src[tag + "_h"]
                        score = diameter_score(h[:, 1] - h[:, 0], dist.max())
                        if dims == 3:
                            np.testing.assert_allclose(score, src[tag + "_ring"], rtol=1e-12)
                        row[state] = score
                        if dims == 2:
                            data[f"{label}_{d}_{state}"] = cloud
                            data[f"{label}_{d}_{state}_h"] = h
                    if dims == 2:
                        recovered = recover(xyz, h)
                        data.update({f"{label}_{d}_{name}": v for name, v in recovered.items()})
                        phi = recovered["phase"]
                    else:
                        phi = src[post + "_phase"]
                    measures, _ = chronology(phi, stages[j], libs[j], "native")
                    row.update(
                        order=measures["native"],
                        c28_deg=measures["native_c28_deg"],
                        r28_deg=measures["native_r28_deg"],
                        support=np.isfinite(phi).mean(),
                    )
                    print(row, flush=True)
                    records.append(row)
    frame = pd.DataFrame(records)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / "scores.csv", index=False)
    save_npz(OUT / "geometry.npz", **data)
    print(frame.groupby(["input", "pcs"]).median().drop(columns="draw").round(4).to_string())


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from .androgen_views import key, treatment
    from .cycle_plot import INK, SUB
    from .early_hvg_plot import ACCENT, LINE, diagram

    frame = pd.read_csv(OUT / "scores.csv").set_index(["input", "draw", "pcs"])
    fig = plt.figure(figsize=(14, 10.3), facecolor="white")
    fig.text(0.027, 0.945, "Androgen response in PC1–2", fontsize=20, color=INK, weight="bold")
    fig.text(
        0.028, 0.909, "93 genes   ·   1,100 cells   ·   11 stages   ·   Local PCA without MAGIC", fontsize=11, color=SUB
    )
    key(fig)
    fig.text(0.529, 0.909, "Red marks the longest-lived loop and its persistence.", fontsize=11, color=SUB)
    xs = [0.245, 0.532, 0.819]
    for j, x in enumerate(xs):
        fig.text(x, 0.859, f"Sample {j + 1}", ha="center", fontsize=14, color=INK, weight="bold")
    with np.load(OUT / "geometry.npz") as z, np.load(DESIGN) as g:
        for (label, _), top in zip(INPUTS, [0.841, 0.454], strict=True):
            fig.add_artist(Line2D([0.027, 0.974], [top, top], transform=fig.transFigure, color=LINE))
            fig.text(0.027, top - 0.09, label.replace(" ", "\n"), color=INK, weight="bold", fontsize=12, va="center")
            u = np.ceil(4.2 * max(z[f"{label}_{d}_after_h"].max() for d in DRAWS)) / 4
            for j, (d, x) in enumerate(zip(DRAWS, xs, strict=True)):
                prefix = f"{label}_{d}_"
                cloud = z[prefix + "after"]
                h = z[prefix + "after_h"]
                t = z[prefix + "trace"]
                ax = fig.add_axes([x - 0.132, top - 0.196, 0.264, 0.182])
                ax.scatter(*cloud.T, c=treatment(g["stage"][j, :N]), s=10, alpha=0.68, lw=0)
                path = cloud[np.r_[t, t[0]]]
                ax.plot(*path.T, color="white", lw=3)
                ax.plot(*path.T, color=ACCENT, lw=1.45)
                ax.set_aspect("equal")
                ax.axis("off")
                diagram(fig.add_axes([x - 0.104, top - 0.323, 0.087, 0.111]), h, u)
                result = frame.loc[(label, d, 2)]
                for dy, name, val in [
                    (0.228, "Ring score", f"{result.after:.3f}"),
                    (0.293, "Stage order", f"{result.order:.1%}"),
                ]:
                    fig.text(x + 0.057, top - dy, name, ha="center", fontsize=10.5, color=SUB)
                    fig.text(x + 0.057, top - dy - 0.027, val, ha="center", fontsize=13, weight="bold", color=INK)
    fig.text(
        0.028,
        0.039,
        "Higher ring scores mean a more prominent loop. Stage order is the fraction of 165 stage triples in chronological circular order.",
        color=SUB,
        fontsize=10.7,
    )
    fig.text(
        0.028,
        0.015,
        "Each cloud uses its own display scale. Persistence diagram axes are shared across samples within each row.",
        color=SUB,
        fontsize=10.7,
    )
    fig.savefig(OUT / "two-pcs.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plot-only", action="store_true")
    if not cli.parse_args().plot_only:
        fit()
    plot()
