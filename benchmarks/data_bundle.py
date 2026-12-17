"""Build a private, portable reanalysis folder and ZIP after successful release checks."""

import argparse
import gzip
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .reanalysis import Study, export_cells
from .storage import HERE, OUT, WORK, sha256

BUNDLE = WORK / "chunter-reanalysis"
FIELDS = {"initial", "phase", "order", "linear", "lifetimes", "harmonics", "harmonics_sd", "losses"}


def copy_checked(source, path, expected=None):
    """Copy only explicit release items or content-addressed inputs and checkpoints."""
    if not source.is_file() or source.is_symlink():
        raise ValueError(f"Expected a regular file for {source}")
    path.parent.mkdir(exist_ok=True, parents=True)
    shutil.copyfile(source, path)
    if sha256(path) != (expected or sha256(source)):
        raise ValueError(f"Unverified file {source}")


def copy_case_files(target, pooled):
    subdir = "luminal" if pooled else ""
    label = "luminal_replay" if pooled else "input_replay"
    inventory = json.loads((OUT / "provenance.json").read_text())[label]
    sources = WORK / subdir
    for name, digest in inventory.items():
        if Path(name).name != name or Path(name).suffix not in {".json", ".npz"}:
            raise ValueError("Unexpected input path")
        copy_checked(sources / "inputs" / name, target / subdir / "inputs" / name, digest)
    with gzip.open(OUT / subdir / "fit_records.json.gz", "rt") as stream:
        fits = json.load(stream)
    for record in fits:
        if record["status"] != "ok":
            raise ValueError("Review any failed fit before packaging")
        task, method = record["task"], record["method"]
        if not all(x.replace("_", "").isalnum() for x in (task, method)):
            raise ValueError("Invalid fit name")
        name = Path("fits") / task / (method + ".npz")
        copy_checked(sources / name, target / subdir / name, record["output"])
    return len(inventory), len(fits)


def validate_local(root, pooled):
    """Check all stored rows and native arrays against the published estimates."""
    rows, methods = 0, 0
    with Study(root=root, pooled=pooled) as data:
        for task in data.tasks():
            cells = data.cells(task)
            x, t = data.inputs(task)
            if x["S"].shape != (len(cells), len(t["genes"])):
                raise ValueError(task + " input dimensions")
            rows += len(cells)
            if "stage" in cells:
                batch = np.char.partition(t["ids"], "_id-")[:, 0]
                if not np.array_equal(cells["sample"], batch):
                    raise ValueError(task + " sample labels")
            for field in ("phase", "stage", "library", "subtype", "arc", "folds"):
                if field in t and not np.array_equal(data.reference(task, field), t[field]):
                    raise ValueError(task + " mismatched " + field)
            for method in data.methods(task):
                methods += 1
                saved = data.checkpoint(task, method)
                for field in FIELDS.intersection(saved):
                    released = data.estimate(task, method, field)
                    if released.dtype != saved[field].dtype or not np.array_equal(released, saved[field]):
                        raise ValueError(f"{task} {method} {field} disagrees with checkpoint")
    return rows, methods


def package(root):
    archive = root.with_suffix(".zip")
    if archive.exists():
        raise FileExistsError(archive)
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    sums = root / "SHA256SUMS"
    entries = [f"{sha256(p)}  {p.relative_to(root)}\n" for p in files if p != sums]
    sums.write_text("".join(entries))
    tmp = archive.with_suffix(".zip.partial")
    with zipfile.ZipFile(tmp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in [sums, *(v for v in files if v != sums)]:
            z.write(path, path.relative_to(root.parent))
    with zipfile.ZipFile(tmp) as z:
        if len(z.namelist()) != len(entries) + 1 or z.testzip() is not None:
            raise ValueError("Archive validation failed")
    tmp.replace(archive)
    print(f"Verified {len(entries)} files in {archive.name}")


def build(target=BUNDLE):
    from .verify_release import verify

    verify(OUT)
    if target.exists() or target.with_suffix(".zip").exists():
        raise FileExistsError("Preserving an existing data bundle. Use a new name for the next build.")
    target.mkdir(parents=True)
    for file in ("reanalysis.py", "reanalysis.ipynb", "TABLES.md", "REANALYSIS.md", "PROTOCOL.md", "DIAGNOSTICS.md"):
        copy_checked(HERE / file, target / file)
    for file in (
        "output/prostate.html",
        "output/androgen.html",
        "output/pdf/androgen.pdf",
        "output/pdf/benchmark-report.pdf",
        "figures/joint.pdf",
        "output/single-example.html",
        "output/gene-count.html",
        "output/projection.html",
        "output/pdf/projection.pdf",
        "output/pdf/pc-diffusion-150.pdf",
        "output/synthetic-3d.html",
        "output/pdf/single-example.pdf",
        "output/pdf/synthetic-3d.pdf",
    ):
        copy_checked(HERE / file, target / file)
    for path in sorted((HERE / "figures/embedding").glob("*")):
        if path.suffix in {".npz", ".json", ".png", ".csv"} and not path.name.startswith("."):
            copy_checked(path, target / "figures/embedding" / path.name)
    # The repository checksum list includes source files outside this portable subset.
    for folder in ("", "luminal", "backend"):
        for p in sorted((OUT / folder).glob("*")):
            if p.is_file() and p.suffix in {".npz", ".json", ".csv", ".gz"}:
                copy_checked(p, target / "results" / folder / p.name)
    for pooled in (False, True):
        inventory, fits = copy_case_files(target, pooled)
        rows, verified = validate_local(target, pooled)
        if fits != verified:
            raise ValueError("Missing fit checkpoints")
        print("Pooled" if pooled else "Original", inventory, "inputs,", rows, "cell rows,", fits, "fits")
    ring = pd.read_csv(OUT / "ring_tests.csv")
    for r in ring.itertuples():
        folder = "nulls_full" if r.panel in {"circle", "mixed", "arc_full", "shuffle_full"} else "nulls"
        name = Path(folder) / (r.task + ".npz")
        copy_checked(WORK / name, target / name, r.sha256)
    print("Verified cell exports", export_cells(target / "cells", root=target))
    package(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=BUNDLE.name, help="New directory name under the benchmark work directory")
    name = parser.parse_args().name
    if not name.replace("-", "").replace("_", "").isalnum() or not name.startswith("chunter-reanalysis"):
        parser.error("Use a name starting with chunter-reanalysis and containing letters, digits, '-' or '_'")
    build(WORK / name)
