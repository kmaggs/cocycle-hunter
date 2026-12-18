"""Export the matched scores, plots and point clouds without source barcodes."""

from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

from ..pilot150.geometry import prepare
from ..pilot150.local import move
from ..pilot150.low_memory import diagram
from ..statistics import diameter_score
from ..storage import save_npz
from .androgen import DRAWS, HERE, B
from .bridge import FOLDER, PERMS
from .coverage import require
from .preview import show
from .trace import trace

OUT = Path(__file__).parent / "androgen-pilot"


def bridge_arrays(arrays):
    """Check recorded intervals before exporting the panel-specific analysis."""
    raw = np.load(FOLDER / "inputs.npy", mmap_mode="r")
    with np.load(FOLDER / "results.npz") as a:
        scores, diam, clouds = a["scores"], a["diameters"], a["clouds"]
        jobs, h, offsets = a["jobs"], a["h1"].astype(float), a["offsets"]
    require(len(jobs) == len(set(map(tuple, jobs))) == 3 * (B + 1 + PERMS), "Missing or duplicated jobs")
    for k, (i, j) in enumerate(jobs):
        diag = h[offsets[k] : offsets[k + 1]]
        require(diameter_score(diag[:, 1] - diag[:, 0], diam[i, j]) == scores[i, j], "Invalid saved score")
    both = np.zeros((len(DRAWS), 2))
    for j, draw in enumerate(DRAWS):
        target = raw[j][:, arrays["panels"][0]].copy(order="C")
        x, _ = prepare(target, "gene_robustnb")
        np.testing.assert_array_equal(move(x, 110, 6), clouds[j])
        for k, (label, p) in enumerate([("before", x), ("after", clouds[j])]):
            key = f"{draw}_{label}"
            diagram_h, d = diagram(p)
            arrays["panel_cloud_" + key] = p
            arrays["panel_h_" + key] = diagram_h
            arrays["panel_diameter_" + key] = np.asarray(d)
            arrays["panel_path_" + key] = trace(p, diagram_h)
            both[j, k] = diameter_score(diagram_h[:, 1] - diagram_h[:, 0], d)
    np.testing.assert_array_equal(both[:, 1], scores[0])
    arrays["panel_scores"] = both
    ix = np.arange(-PERMS, B + 1)
    frame = pd.DataFrame(scores[ix], columns=[f"after_{draw}" for draw in DRAWS])
    frame.insert(0, "panel", ix)
    frame.to_csv(OUT / "panel_depth.csv", index=False)


def export():
    OUT.mkdir(exist_ok=True)
    arrays = {}
    with np.load(HERE / "reference.npz") as r:
        for name in ["stage", "library", "subtype"]:
            arrays[name] = r[name]
    for kind, fits, paths in [("pooled", "fits/0000.npz", "traces.npz"), ("l1", "l1.npz", "l1_traces.npz")]:
        with np.load(HERE / fits) as f, np.load(HERE / paths) as p:
            arrays[kind + "_scores"] = f["scores"]
            for draw in DRAWS:
                for label in ["before", "after"]:
                    key = f"{draw}_{label}"
                    for field in ["h", "cloud", "diameter"]:
                        arrays[f"{kind}_{field}_{key}"] = f[f"{field}_{key}"]
                    arrays[f"{kind}_path_{key}"] = p[key]
    with np.load(HERE / "scores.npz") as f:
        scores = f["scores"]
        med = np.median(scores, axis=1)
        np.testing.assert_array_equal(scores[0], arrays["pooled_scores"])
        np.testing.assert_array_equal(med, f["medians"])
    with np.load(HERE / "panels.npz") as p, np.load(HERE / "design.npz") as d:
        panels, bins = p["panels"], p["bins"]
        require(panels.shape == (B + 1, 93) and np.all(np.diff(panels, axis=1) > 0), "Invalid panels")
        require((np.sort(bins[panels], axis=1) == np.sort(bins[d["target"]])).all(), "Mismatched bins")
        arrays.update(panels=panels, bins=bins, genes=d["names"], mean=d["mean"], freq=d["freq"])
    bridge_arrays(arrays)
    save_npz(OUT / "geometry.npz", **arrays)
    frame = pd.DataFrame({"panel": np.arange(B + 1)})
    for j, label in enumerate(("before", "after")):
        for i, draw in enumerate(DRAWS):
            frame[f"{label}_{draw}"] = scores[:, i, j]
        frame[label + "_median"] = med[:, j]
    frame["increase"] = med[:, 1] - med[:, 0]
    frame.to_csv(OUT / "matched.csv", index=False)
    for draw in DRAWS:
        show(draw)
        name = f"view-{draw}.png"
        copyfile(HERE / name, OUT / name)


if __name__ == "__main__":
    export()
