"""Unit tests for the stand-alone reader with small, artificial file fixtures."""

import gzip
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from .data_bundle import package
from .phase_metrics import TAU, rank_phase
from .reanalysis import Study, export_cells, rank_angles
from .storage import sha256


def test_rank_spacing_preserves_ties_and_wraps():
    x = np.array([-0.2, 0.0, 0.6, TAU, 0.6, 3.14, -2.4])
    np.testing.assert_array_equal(rank_angles(x), rank_phase(x))
    for bad in ([0, 0, TAU], [0, 1, float("nan")], [0, 1], [[1, 2, 3]]):
        with pytest.raises(ValueError):
            rank_angles(bad)


def fixture_directory(root, pooled):
    out = root / "results" / ("luminal" if pooled else "")
    data = root / ("luminal" if pooled else "")
    out.mkdir(parents=True)
    (data / "inputs").mkdir(parents=True)
    tmp = "prostate_49001"
    tasks = [tmp] if pooled else [tmp, "mixed_19001", "cap_39001"]
    pd.DataFrame([{"task": t, "method": "chunter", "status": "ok"} for t in tasks]).to_csv(
        out / "fits.csv", index=False
    )
    npz, models = {}, {}
    ids = np.array(["T00_a_1_id-A", "T00_a_2_id-B", "T01_b_1_id-C", "T01_b_2_id-D"])
    for t in tasks:
        npz[t + "__id"] = np.array([hashlib.sha256(s.encode()).hexdigest()[:24] for s in ids])
        npz[t + "__genes"] = np.array(["A", "B"])
        if t.startswith("prostate"):
            npz[t + "__stage"] = np.array([0, 0, 1, 1])
            npz[t + "__library"] = np.array([1, 2, 1, 2])
            if pooled:
                npz[t + "__subtype"] = np.array([1, 2, 3, 1])
        else:
            npz[t + "__folds"] = np.array([0, 0, 1, 1])
            if t.startswith("mixed"):
                npz[t + "__phase"] = np.array([0, -1.0, 3.1, 0.4])
                npz[t + "__arc"] = np.array([1.0, 0.5, 0.19, 0.1])
        models[t + "__chunter__phase"] = np.array([-1.11, 1.3, 2.84, -2.81])
    np.savez(out / "references.npz", **npz)
    np.savez(out / "estimates.npz", **models)
    check = data / "fits" / tmp / "chunter.npz"
    check.parent.mkdir(parents=True)
    np.savez(check, phase=models[tmp + "__chunter__phase"])
    with gzip.open(out / "fit_records.json.gz", "wt") as f:
        json.dump([{"task": tmp, "status": "ok", "method": "chunter", "output": sha256(check)}], f)
    features = data / "inputs" / (tmp + ".npz")
    truth = data / "inputs" / (tmp + ".truth.npz")
    np.savez(features, S=np.arange(8).reshape(4, 2))
    np.savez(truth, ids=ids, genes=np.array(["A", "B"]))
    if not pooled:
        (out / "prostate_design.json").write_text(
            json.dumps({"stages": ["Day A", "Day B"], "after_qc": {s.split("_id-")[0]: 1 for s in ids}})
        )
    return {p.name: sha256(p) for p in (features, truth)}


def test_export_and_fingerprint_checks(tmp_path):
    items = tmp_path / "results"
    base = fixture_directory(tmp_path, False)
    extra = fixture_directory(tmp_path, True)
    (items / "provenance.json").write_text(json.dumps({"input_replay": base, "luminal_replay": extra}))
    t = "prostate_49001"
    with Study(root=tmp_path) as s, Study(root=tmp_path, pooled=True) as pooled:
        assert s.tasks("prostate") == pooled.tasks() == (t,)
        assert pooled.cells(t).subtype.tolist() == ["L1", "L2", "L3", "L1"]
        assert s.cells(t)["sample"].tolist() == ["T00_a_1", "T00_a_2", "T01_b_1", "T01_b_2"]
        assert s.cells(t).stage_label.tolist() == ["Day A", "Day A", "Day B", "Day B"]
        assert s.inputs(t)[0]["S"].shape == (4, 2)
        np.testing.assert_array_equal(s.estimate(t, "chunter"), s.checkpoint(t, "chunter")["phase"])
        with pytest.raises(KeyError):
            s.estimate(t, "absent")
        assert "gradient" in s.cells("mixed_19001")
        assert "true_phase" not in s.cells("cap_39001")
        (tmp_path / "inputs" / (t + ".npz")).write_bytes(b"corrupt test")
        with pytest.raises(ValueError, match="Fingerprint"):
            s.inputs(t)
        (tmp_path / "fits" / t / "chunter.npz").write_bytes(b"corrupt test")
        with pytest.raises(ValueError, match="Fingerprint"):
            s.checkpoint(t, "chunter")
    dest = tmp_path / "cells"
    assert export_cells(dest, root=tmp_path) == {"prostate": 8, "simulations": 4, "fibroblasts": 4}
    with pytest.raises(FileExistsError):
        export_cells(dest, root=tmp_path)
    package(dest)
    with zipfile.ZipFile(dest.with_suffix(".zip")) as z:
        for line in z.read("cells/SHA256SUMS").decode().splitlines():
            digest, name = line.split("  ")
            assert digest == hashlib.sha256(z.read("cells/" + name)).hexdigest()
    with pytest.raises(FileExistsError):
        package(dest)
