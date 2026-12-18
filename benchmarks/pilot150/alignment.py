"""Context only. Compare the pilot to existing orderings on the original reduced inputs."""

import argparse
import csv
import io
from contextlib import redirect_stdout

import numpy as np

from ..audit import blinded, read_fit
from ..statistics import bootstrap_means
from ..storage import INPUTS, save_npz, sha256, write_json
from ..synthetic_scores import scores
from . import confirmation as c
from . import ring, tables
from .data import BASE
from .fit import fit
from .geometry import prepare
from .projections import directions
from .records import require, verify_scores

PANELS = ("circle_small", "mixed_small")
PRIOR = ("chunter", "chunter2", "pca", "velocycle", "scprisma", "scprisma300", "scprisma_numpy", "scprisma_alpha")
METHODS = (c.STRONG, c.DIFFUSION, ring.METHODS[1], c.ADJUST, c.MEAN)
LOCAL = BASE / "alignment"
OUT = tables.OUT.parent / "alignment"


def observed(panel, seed, method):
    key = f"{panel}_{seed}"
    raw = INPUTS / f"{key}.npz"
    with np.load(raw) as data:
        x, d = prepare(data["S"], method)
    require(d is None and len(x) == 600, "Changed inputs")
    old = ring.FOLDER / f"{key}_{method}.npz"
    h = None
    if method in ring.METHODS:
        with np.load(old) as a:
            require(a["source"].item() == sha256(raw) and a["name"].item() == key and a["method"].item() == method, key)
            np.testing.assert_array_equal(x, a["xyz"])
            _, h = verify_scores(a, 100)
    path = LOCAL / f"{key}_{method}.npz"
    if not path.exists():
        with redirect_stdout(io.StringIO()):
            answer = fit(x)
        save_npz(path, **answer, source=sha256(raw), method=method)
    with np.load(path) as src:
        require(src["source"].item() == sha256(raw) and src["method"].item() == method, key)
        np.testing.assert_array_equal(x, src["xyz"])
        if h is not None:
            np.testing.assert_array_equal(h, src["h1"][np.lexsort(src["h1"].T)])
        return src["phase"], x


# Archive availability when work on the broader benchmark was paused.
ALL = tuple(range(19001, 19021))
COMMON = ALL[:-1]
ALPHA = (*ALL[:12], 19018)
SUBSETS = {"primary19": COMMON, "complete20": ALL, "alpha13": ALPHA}
ARCHIVED = {m: ALL for m in PRIOR} | {"scprisma": COMMON, "scprisma300": COMMON, "scprisma_alpha": ALPHA}
METRICS = ("agreement", "native", "arc_gain", "arc_native", "arc_dcor")
ARCHIVE = OUT / "angles.npz"


def extract():
    """Use the same inputs and order as the archived benchmark. No competitor is refit."""
    saved, sources = {}, {}
    for seed in ALL:
        labels = None
        for panel in PANELS:
            key = f"{panel}_{seed}"
            data, ref, guard = blinded(key)
            require(data["S"].shape == (600, 150 if panel == PANELS[0] else 300), key)
            np.testing.assert_array_equal(data["depth"], data["S"].sum(1))
            if labels is None:
                labels = ref
            for k in ("phase", "ids", "arc", "folds"):
                np.testing.assert_array_equal(ref[k], labels[k])
                saved[f"{key}__{k}"] = ref[k]
            sources[key] = {**guard, "outputs": {}}
            for name, subset in ARCHIVED.items():
                if seed in subset:
                    meta, result = read_fit(key, name, guard)
                    require(result is not None, key + name)
                    saved[f"{key}__fit__{name}"] = result["phase"]
                    sources[key]["outputs"][name] = meta["output"]
            for recipe in METHODS:
                phase, x = observed(panel, seed, recipe)
                saved[f"{key}__fit__{recipe}"] = phase
                sources[key]["outputs"][recipe] = sha256(LOCAL / f"{key}_{recipe}.npz")
                if recipe in (c.ADJUST, c.STRONG, c.DIFFUSION):
                    for label, axes, p in directions(x):
                        if label in ("12", "radius"):
                            saved[f"{key}__fit__{label}_{recipe}"] = p
                            saved[f"{key}__axes__{label}_{recipe}"] = axes
        print("Paired", seed, flush=True)
    save_npz(ARCHIVE, **saved)
    write_json(OUT / "source.json", {"panels": sources, "angles_sha256": sha256(ARCHIVE)})


def evaluate():
    """Call the original simulation scorer on all estimates with no detection threshold."""
    import json

    require(sha256(ARCHIVE) == json.loads((OUT / "source.json").read_text())["angles_sha256"], "Changed phase archive")
    with np.load(ARCHIVE, allow_pickle=False) as a:
        for seed in ALL:
            for panel in PANELS:
                key = f"{panel}_{seed}"
                truth = {k: a[f"{key}__{k}"] for k in ("phase", "arc", "folds")}
                prefix = key + "__fit__"
                for field in sorted(k for k in a.files if k.startswith(prefix)):
                    name = field.removeprefix(prefix)
                    phase = a[field]
                    require(phase.shape == (600,) and np.isfinite(phase).all(), field)
                    result, _ = scores(panel, {}, truth, phase)
                    axes = f"{key}__axes__{name}"
                    yield {
                        "panel": panel,
                        "draw": seed,
                        "method": name,
                        "axes": a[axes].item() if axes in a else "",
                        **result,
                    }


def csv_file(name, rows):
    items = list(rows)
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)


def summarize():
    rows = list(evaluate())
    csv_file("by_draw", rows)
    values = {(r["method"], r["draw"], r["panel"]): r for r in rows}
    require(len(rows) == len(values), "Duplicate ordering")
    methods = list(dict.fromkeys(r["method"] for r in rows))
    means, deltas = [], []
    for method in methods:
        expected = set(ARCHIVED.get(method, ALL))
        for panel in PANELS:
            require({r["draw"] for r in rows if r["method"] == method and r["panel"] == panel} == expected, method)
    for subset, seeds in SUBSETS.items():
        for method in methods:
            if not set(seeds).issubset(ARCHIVED.get(method, ALL)):
                continue
            summary = {"subset": subset, "method": method, "n": len(seeds)}
            for panel in PANELS:
                group = "mixed" if panel == "mixed_small" else "isolated"
                for metric in METRICS if group == "mixed" else METRICS[:2]:
                    obs = np.array([values[method, s, panel][metric] for s in seeds])
                    summary[group + "_" + metric] = obs.mean()
                    if method != c.STRONG:
                        diff = np.array([values[c.STRONG, s, panel][metric] for s in seeds]) - obs
                        oriented = -diff if metric.startswith("arc_") else diff
                        deltas.append(
                            {
                                "subset": subset,
                                "panel": panel,
                                "measure": metric,
                                "target": c.STRONG,
                                "reference": method,
                                **bootstrap_means(diff),
                                "target_better": int((oriented > 1e-12).sum()),
                                "reference_better": int((oriented < -1e-12).sum()),
                                "ties": int((np.abs(diff) <= 1e-12).sum()),
                            }
                        )
            means.append(summary)
            if subset == "primary19":
                print(
                    method, *(round(summary[k], 4) for k in ("isolated_agreement", "mixed_agreement", "mixed_arc_gain"))
                )
    csv_file("means", means)
    csv_file("paired", deltas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract", action="store_true", help="Collect original archive and score pilot geometries first"
    )
    if parser.parse_args().extract:
        extract()
    summarize()
