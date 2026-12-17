"""Compile only validated checkpoints into auditable task-level tables and prediction archives."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import full_ring
from .audit import campaign, diagnostics, expected, identifier_hashes, load_npz, require
from .markers import marker_errors, marker_readout, paired_adapter_check
from .phase_metrics import circular_agreement
from .regeneration import overlap_agreement, stage_readout
from .ring_nulls import CONTROLS, N, sources
from .run import CORE, GROUPS, HDF, LARGE, MOUSE, REDUCED, tasks
from .sensitivity import PINNED
from .statistics import holm, permutation_signs, stage_test
from .storage import FITS, INPUTS, OUT, ROOT, WORK, save_npz, sha256, write_json
from .synthetic_scores import filter_readout, reference_peaks, scores


def write_csv(path, table):
    path.parent.mkdir(exist_ok=True, parents=True)
    # Keep the round-trip representation. Premature rounding can change close comparisons.
    table.to_csv(path, index=False, lineterminator="\n")


def null_scores(key):
    path = WORK / "nulls" / f"{key}.npz"
    record = load_npz(path)
    group, label = key.rsplit("_", 1)
    guard = {
        "counts": sha256(INPUTS / f"{key}.npz"),
        "fit": sha256(FITS / key / "chunter.npz"),
        "seed": 61000 + int(label) + 1000 * CONTROLS.index(group),
        **sources(),
    }
    require(all(record[k].item() == v for k, v in guard.items()), key + " null setup")
    null = record["scores"][1:]
    obs = float(record["scores"][0])
    require(len(null) == N and np.isfinite(record["scores"]).all(), key + " null replicates")
    return {
        "score": obs,
        "permutations": N,
        "null_mean": null.mean(),
        "null_95": np.quantile(null, 0.95),
        "p": (1 + int((null >= obs).sum())) / (len(null) + 1),
        "null_min_cells": int(record["cells"][1:].min()),
        "sha256": sha256(path),
    }, null


class Compilation:
    def __init__(self, preview=False):
        self.preview = preview
        self.tables = defaultdict(list)
        self.directions = defaultdict(list)
        self.refits = defaultdict(dict)
        self.phases = {}
        self.references = {}
        self.losses = {}
        self.metadata = []
        self.config = json.loads((INPUTS / "cap.json").read_text()) if (INPUTS / "cap.json").exists() else None

    def add(self, name, shared, values):
        if isinstance(values, dict):
            values = [values]
        self.tables[name].extend({**shared, **row} for row in values)

    def include(self, group, key, data, truth, reports, fits):
        shared = {"panel": group, "task": key, "draw": int(key.rsplit("_", 1)[1])}
        if data is None:
            self.add("skipped", shared, json.loads((INPUTS / f"{key}.skip.json").read_text()))
            return
        if not self.preview:
            require(set(reports) == set(expected(key)), key + " report count")
        n, g = data["S"].shape
        self.add(
            "inputs",
            shared,
            {
                "cells": n,
                "genes": g,
                "excluded_cells": len(truth["excluded_ids"]),
                "excluded_genes": len(truth["excluded_genes"]),
                "prior_genes": int(data["prior"].sum()),
                "zero_u": int((data["U"].sum(1) == 0).sum()) if "U" in data else None,
                "feature_sha": sha256(INPUTS / f"{key}.npz"),
                "label_sha": sha256(INPUTS / f"{key}.truth.npz"),
            },
        )
        self.references[key + "__id"] = identifier_hashes(truth["ids"])
        for field in ("stage", "library", "folds", "phase", "arc", "genes", "excluded_genes"):
            if field in truth:
                self.references[key + "__" + field] = truth[field]
        ref = None
        if group == "switch":
            peaks = json.loads((INPUTS / f"{key}.peaks.json").read_text())["peaks"]
            ref = reference_peaks(truth, peaks)
            self.references[key + "__noiseless_peaks"] = ref
            self.add("periods", shared, {"complete": len(peaks) - 1, "peaks": " ".join(map(str, peaks))})
        for method, obj in reports.items():
            result = fits.get(method)
            self.metadata.append(obj)
            self.add("fits", shared, diagnostics(obj, result))
            if result is None:
                self.add("failures", shared, {"method": method, "error": obj["traceback"].strip().splitlines()[-1]})
                continue
            for field in ("phase", "linear", "initial", "order", "lifetimes", "harmonics", "harmonics_sd"):
                if field in result:
                    self.phases[f"{key}__{method}__{field}"] = result[field]
            if "losses" in result:
                self.losses[f"{key}__{method}"] = result["losses"]
            if group in LARGE + REDUCED and "phase" in result:
                row, genes = scores(group, data, truth, result["phase"], reference=ref)
                self.add("simulation", shared, {"method": method, **row})
                if genes:
                    self.add("switch_genes", shared, [{"method": method, **z} for z in genes])
            if group in HDF:
                anchor, markers = marker_readout(self.config, key, data, truth, method, result["phase"])
                self.add("anchors", shared, anchor)
                self.add("markers", shared, markers)
                names = self.config["panels"][key]["validation"]
                self.add("marker_errors", shared, marker_errors(names, data["depth"], truth, method, result["phase"]))
            if group in MOUSE:
                if "phase" in result:
                    self.prostate(shared, truth, method, result["phase"])
                if "linear" in result:
                    self.prostate(shared, truth, "pc1" if method == "pca" else method, result["linear"])
        if PINNED in fits and "velocycle" in fits:
            a, b = fits["velocycle"]["phase"], fits[PINNED]["phase"]
            self.add(
                "dependency_check",
                shared,
                {"rank_agreement": circular_agreement(a, b), "native_agreement": circular_agreement(a, b, ranks=False)},
            )
        if group in CONTROLS and (not self.preview or (WORK / "nulls" / f"{key}.npz").exists()):
            row, null = null_scores(key)
            self.add("ring_tests", shared, row)
            self.references[key + "__null"] = null
        if group == "mixed_small" and "scprisma_filter" in fits:
            self.add("filter", shared, filter_readout(data, truth, fits))
        if group == "cap" and {"velocycle", "velocycle_s", "velocycle_total"} <= fits.keys():
            self.add(
                "adapter", shared, paired_adapter_check(fits["velocycle"], fits["velocycle_s"], fits["velocycle_total"])
            )

    def prostate(self, shared, truth, method, values):
        linear = method in ("pc1", "dpt")
        for scale in ("rank",) if linear else ("rank", "native"):
            measures, stages, theta = stage_readout(truth, method, values, scale, shared["draw"] + 20000)
            details = {**shared, "method": method, "scale": scale}
            self.add("prostate", details, measures)
            self.add("stages", details, stages)
            self.directions[shared["panel"], method, scale].append(theta)
        self.refits[shared["panel"], method][shared["draw"]] = (truth["ids"], values)

    def permute(self):
        if not self.directions:
            return
        table = permutation_signs()
        primary = []
        for (panel, method, scale), angles in self.directions.items():
            if len(angles) < 2:
                continue
            row = {
                "panel": panel,
                "method": method,
                "scale": scale,
                "draws": len(angles),
                **stage_test(np.stack(angles), table),
            }
            self.tables["stage_tests"].append(row)
            if panel == "prostate" and method in CORE and scale == "rank":
                primary.append(row)
        if len(primary) == 4 and all(row["draws"] == 20 for row in primary):
            for row, q in zip(primary, holm([z["p"] for z in primary])):
                row["holm_4"] = q
        for (panel, method), fits in self.refits.items():
            if len(fits) > 1:
                self.add(
                    "overlap", {"panel": panel, "method": method}, overlap_agreement(fits, method in ("pc1", "dpt"))
                )

    def save(self, root):
        self.permute()
        if not self.preview:
            for num in range(19001, 19021):
                for cond in full_ring.CONDITIONS:
                    key = f"{cond}_{num}"
                    row, null = full_ring.data(key)
                    self.add("ring_tests", {"panel": cond, "task": key, "draw": num}, row)
                    self.references[key + "__null"] = null
        root.mkdir(parents=True, exist_ok=True)
        tables = {}
        for name, rows in self.tables.items():
            if rows:
                table = pd.DataFrame(rows)
                require(not np.isinf(table.select_dtypes(include="number").values).any(), name + " numerical table")
                write_csv(root / f"{name}.csv", table)
                tables[name] = table
        if self.preview:
            return tables
        from .summaries import summarize

        for name, table in summarize(tables).items():
            write_csv(root / f"{name}.csv", table)
        # Include the array order so an analysis can be independently checked from
        # public predictions. The full count matrices remain with the providers.
        for name, fields in (("estimates", self.phases), ("references", self.references), ("losses", self.losses)):
            save_npz(root / f"{name}.npz", **fields)
        for name in ("cap", "prostate"):
            write_json(root / f"{name}_design.json", json.loads((INPUTS / f"{name}.json").read_text()))
        # Strip machine-specific paths from any third-party warnings or tracebacks.
        meta = json.dumps(self.metadata, sort_keys=True, allow_nan=False)
        for path, sub in [(str(ROOT), "."), (str(Path.home()), "~")]:
            meta = meta.replace(path, sub)
        with gzip.GzipFile(str(root / "fit_records.json.gz"), "wb", mtime=0) as dest:
            dest.write((meta + "\n").encode())
        return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview", action="store_true", help="Allow incomplete data and only write to the work directory"
    )
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--limit", type=int, help="Inspect a prefix of each panel in preview mode")
    options = parser.parse_args()
    if not options.preview and (tuple(options.groups) != GROUPS or options.limit):
        parser.error("A partial run requires --preview")
    run = Compilation(options.preview)
    for group, key, data, truth, reports, fits in campaign(options.groups, partial=options.preview):
        if options.limit and key not in tasks(group)[: options.limit]:
            continue
        print("Validating and scoring", key, len(reports), flush=True)
        run.include(group, key, data, truth, reports, fits)
    frames = run.save(WORK / "preview" if options.preview else OUT)
    print("Rows", {k: len(v) for k, v in frames.items()})
