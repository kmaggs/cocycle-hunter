"""Read aligned benchmark results without installing a single-cell toolkit.

Use with the public tables, or with the optional local inputs and checkpoints.
NumPy and pandas are the only dependencies. See reanalysis.ipynb for examples.
"""

import gzip
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

TAU = 2 * np.pi
ROOT = Path(__file__).resolve().parent


def rank_angles(angles):
    """Circular ranks in radians. Preserve ties, origin convention and input order."""
    a = np.asarray(angles, dtype=float)
    if a.ndim != 1 or len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Provide a finite angle for every cell")
    if np.allclose(np.exp(1j * (a % TAU)), np.exp(1j * (a[0] % TAU)), rtol=0, atol=1e-12):
        raise ValueError("Constant angles have no defined order")
    return TAU * (pd.Series(a % TAU).rank(method="average").to_numpy() - 1) / len(a)


def read_npz(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"{path} requires the local inputs or the portable data bundle")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Fingerprint mismatch for {path.name}")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


class Study(ExitStack):
    """Use one context per cohort. All positional arrays follow the release row order."""

    def __init__(self, *, pooled=False, root=ROOT, work=None):
        super().__init__()
        base = Path(root)
        if work is None:
            work = base if (base / "inputs").is_dir() else Path(os.getenv("CHUNTER_WORK", base / ".run"))
        self.cohort = "pooled" if pooled else "original"
        self.primary = base / "results"
        subdir = "luminal" if pooled else ""
        self.directory = self.primary / subdir
        self.work = Path(work) / subdir
        self.info = pd.read_csv(self.directory / "fits.csv", float_precision="round_trip")
        if self.info.duplicated(["task", "method"]).any():
            raise ValueError("Duplicate entry for a task and method")
        self._tasks = self.info[self.info.status == "ok"].groupby("task").method.agg(tuple).to_dict()
        self._files = {}
        self._digests = None

    def array(self, name):
        if name not in self._files:
            self._files[name] = self.enter_context(np.load(self.directory / (name + ".npz"), allow_pickle=False))
        return self._files[name]

    def tasks(self, panel=None):
        return tuple(k for k in self._tasks if panel is None or k.rsplit("_", 1)[0] == panel)

    def methods(self, task):
        return self._tasks[task]

    def reference(self, task, field):
        return self.array("references")[f"{task}__{field}"]

    def estimate(self, task, method, field="phase"):
        if method not in self.methods(task):
            raise KeyError(f"No fit for {task} and {method} in {self.cohort}")
        if field == "losses":
            return self.array("losses")[f"{task}__{method}"]
        return self.array("estimates")[f"{task}__{method}__{field}"]

    def cells(self, task):
        """One row per cell, including labels and aligned native and rank angles."""
        panel, draw = task.rsplit("_", 1)
        ids = self.reference(task, "id").astype(str)
        if not len(ids) or len(set(ids)) != len(ids):
            raise ValueError("Nonunique or empty row identifiers")
        data = {
            "cohort": self.cohort,
            "panel": panel,
            "task": task,
            "draw": int(draw),
            "row": np.arange(len(ids)),
            "id_hash": ids,
        }
        if panel.startswith("prostate"):
            design = json.loads((self.primary / "prostate_design.json").read_text())
            stage = self.reference(task, "stage")
            labels = np.asarray(design["stages"])[stage]
            library = self.reference(task, "library")
            batches = {(int(s[1:3]), int(s[-1])): s for s in design["after_qc"]}
            data.update(
                stage=stage,
                stage_label=labels,
                library=library,
                sample=[batches[t, i] for t, i in zip(stage, library, strict=True)],
                subtype=np.char.add("L", self.reference(task, "subtype").astype(str))
                if self.cohort == "pooled"
                else "L1",
            )
        else:
            data["cell_fold"] = self.reference(task, "folds")
            if not panel.startswith("cap"):
                control = panel in ("arc", "shuffle")
                data["control_phase" if control else "true_phase"] = self.reference(task, "phase").astype(float)
                if panel != "switch":
                    has_gradient = panel in ("mixed", "mixed_small", "arc")
                    data["gradient" if has_gradient else "control_gradient"] = self.reference(task, "arc").astype(float)
        for method in self.methods(task):
            if method == "scprisma_filter":
                continue
            if method in ("pca", "pca_su", "dpt"):
                data[method + "_linear"] = self.estimate(task, method, "linear").astype(float)
            if method != "dpt":
                raw = self.estimate(task, method)
                data[method + "_rad"] = raw
                data[method + "_rank_rad"] = rank_angles(raw)
        frame = pd.DataFrame(data)
        if frame.isna().any().any():
            raise ValueError("Missing cell data for " + task)
        return frame

    def inputs(self, task):
        """Return verified count and label arrays from the local data, including source IDs."""
        self.methods(task)
        source = json.loads((self.primary / "provenance.json").read_text())
        inventory = source["luminal_replay" if self.cohort == "pooled" else "input_replay"]
        x, t = [read_npz(self.work / "inputs" / f, inventory[f]) for f in (task + ".npz", task + ".truth.npz")]
        hashed = [hashlib.sha256(i.encode()).hexdigest()[:24] for i in t["ids"]]
        if not np.array_equal(self.reference(task, "id").astype(str), hashed):
            raise ValueError("Cell identity mismatch")
        if not np.array_equal(self.reference(task, "genes"), t["genes"]):
            raise ValueError("Gene identity mismatch")
        return x, t

    def checkpoint(self, task, method):
        """Return the original saved arrays, including outputs outside the public estimates."""
        if method not in self.methods(task):
            raise KeyError(f"No fit for {task} and {method}")
        if self._digests is None:
            with gzip.open(self.directory / "fit_records.json.gz", "rt") as stream:
                self._digests = {
                    (r["task"], r["method"]): r["output"] for r in json.load(stream) if r["status"] == "ok"
                }
        path = self.work / "fits" / task / (method + ".npz")
        return read_npz(path, self._digests[task, method])


def export_cells(destination, *, root=ROOT):
    """Write one joinable, compressed cell table per experiment. No source barcodes."""
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=True)
    experiments = ("prostate", "fibroblasts", "simulations")
    for key in experiments:
        previous = target / (key + ".csv.gz")
        if previous.exists() or previous.is_symlink():
            raise FileExistsError("Preserving an existing export at " + str(previous))
    counts = {}
    with Study(root=root) as primary, Study(root=root, pooled=True) as pooled:
        for experiment in experiments:
            frames = []
            for study in (primary, pooled):
                for task in study.tasks():
                    category = (
                        "prostate"
                        if task.startswith("prostate_")
                        else "fibroblasts"
                        if task.startswith("cap_")
                        else "simulations"
                    )
                    if category == experiment:
                        frames.append(study.cells(task))
            if not frames:
                raise ValueError(f"No records found for {experiment}")
            df = pd.concat(frames, ignore_index=True)
            if df.duplicated(["cohort", "task", "id_hash"]).any():
                raise ValueError("Duplicate cell within a sampled task")
            path = target / (experiment + ".csv.gz")
            df.to_csv(path, index=False, compression={"method": "gzip", "compresslevel": 4, "mtime": 0})
            replay = pd.read_csv(path, float_precision="round_trip", dtype={"id_hash": str})
            pd.testing.assert_frame_equal(df, replay, check_dtype=False, check_exact=True)
            counts[experiment] = len(df)
    return counts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True, type=Path, help="Directory for the three CSV files")
    print(export_cells(parser.parse_args().export))
