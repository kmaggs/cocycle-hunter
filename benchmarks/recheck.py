"""Independent recalculation of readouts from archived orders and rebuilt input files.

Use pivoted QR with simultaneous outcomes for the expression readouts. Do not
import the fitting, marker, simulation-scoring or stage-scoring implementations.
"""

import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.linalg import lstsq
from scipy.stats import rankdata

from .storage import INPUTS, OUT, sha256

TAU = 2 * np.pi


def check(a, b, message):
    np.testing.assert_allclose(a, b, equal_nan=True, atol=2e-8, rtol=2e-7, err_msg=message)


def coefficients(x, y):
    c, _, rank, _ = lstsq(x, y, lapack_driver="gelsy")
    if rank != x.shape[1]:
        raise ValueError("Unidentified validation model")
    return c


def harmonic(x, phase):
    return np.column_stack([x, np.cos(phase), np.sin(phase)])


def crossvalidate(y, x, phase, groups):
    """Estimate all marker columns in parallel, keeping the same held-out rows."""
    errors = []
    for design in [x, harmonic(x, phase)]:
        prediction = np.empty_like(y, dtype=float)
        for group in np.unique(groups):
            target = groups == group
            beta = coefficients(design[~target], y[~target])
            prediction[target] = np.einsum("ij,jk->ik", design[target], beta)
        errors.append(np.sum((prediction - y) ** 2, axis=0))
    return 1 - errors[1] / errors[0]


def peaks(y, x, phase):
    c = coefficients(harmonic(x, phase), y)
    return c[-2] + 1j * c[-1]


def order(v, linear=False):
    return (rankdata(v if linear else np.mod(v, TAU)) - 1) * TAU / len(v)


def validate_fold(key, table, anchor_table, design, data, truth, est):
    names = design["panels"][key]["validation"]
    if set(names + design["anchors"]) & set(truth["genes"]):
        raise ValueError("Reserved genes in predictor panel")
    ids = pd.Series(truth["ids"]).str.partition(":")[0]
    one_hot = pd.get_dummies(ids, drop_first=True, dtype=float).to_numpy()
    groups = truth["folds"]
    if len(np.unique(groups)) != 5:
        raise ValueError("Cell folds")
    for (m, scale, adjust), block in table.groupby(["method", "scale", "adjustment"]):
        v = est[f"{key}__{m}__phase"]
        phi = order(v) if scale == "rank" else v
        ref = block.set_index("gene", verify_integrity=True).loc[names]
        vectors = []
        for suffix, field in [("s", "depth"), ("u", "udepth")]:
            depth = data[field]
            base = np.c_[np.ones(len(phi)), np.log(depth)]
            if adjust == "depth_prefix":
                base = np.c_[base, one_hot]
            y = np.log1p(truth["validation_" + suffix].astype(float) * 10000 / depth[:, None])
            fit = peaks(y, base, phi)
            vectors.append(fit)
            record = ref["amplitude_" + suffix] * np.exp(1j * ref["peak_" + suffix])
            check(fit, record, key + " RNA coefficients")
            check(crossvalidate(y, base, phi, groups), ref["gain_" + suffix], key + " RNA prediction")
            if suffix == "s":
                x = np.log1p(truth["orientation"].astype(float) * 10000 / depth[:, None])
                z = peaks((x - x.mean(0)) / x.std(0), base, phi)
                orientation = np.sign(np.angle(z[4:].mean() / z[:4].mean()))
                anchor = anchor_table.loc[(m, scale, adjust)]
                check(orientation, anchor.direction, key + " anchor direction")
                check(abs(np.angle(z[4:].mean() / z[:4].mean())), anchor.separation, key + " anchor angle")
        delta = np.angle(vectors[0] * vectors[1].conj())
        check(abs(delta), ref.abs_offset, key + " unsigned offset")
        directed = orientation * delta
        directed[(orientation == 0) | (np.abs(vectors).min(axis=0) <= 1e-12)] = np.nan
        check(directed, ref.offset, key + " oriented offset")


def stage_triples(v, stage):
    """Count cyclic orderings directly using positive directed arc lengths."""
    means = np.asarray([np.angle(np.exp(1j * v[stage == k]).mean()) for k in range(11)])
    a, b, c = means[np.array(list(itertools.combinations(range(11), 3)))].T
    left, right = (b - a) % TAU, (c - a) % TAU
    separation = np.min([left, right, TAU - left, TAU - right, np.abs(right - left)], axis=0)
    correct = np.where(separation <= 1e-10, 0.5, left < right).mean()
    return max(correct, 1 - correct)


def validate_stage(key, table, truth, est):
    stage, library = truth["stage"], truth["library"]
    if len(truth["excluded_ids"]) == 0 and not np.all(np.bincount(2 * stage + library - 1, minlength=22) == 50):
        raise ValueError("Stage balance")
    for row in table.itertuples():
        m = "pca" if row.method == "pc1" else row.method
        linear = row.method in ("pc1", "dpt")
        v = est[f"{key}__{m}__{'linear' if linear else 'phase'}"]
        if row.scale == "rank":
            v = order(v, linear)
        for lib, target in [(None, row.triplets), (1, row.series_1), (2, row.series_2)]:
            subset = np.ones(len(stage), bool) if lib is None else library == lib
            check(stage_triples(v[subset], stage[subset]), target, key + " triplet fraction")


def validate_sim(key, table, truth, est):
    if "arc" not in truth or key.startswith("shuffle_"):
        return
    for row in table.itertuples():
        v = est[f"{key}__{row.method}__phase"]
        for phase, score in [(order(v), row.arc_gain), (v, row.arc_native)]:
            gain = crossvalidate(truth["arc"][:, None], np.ones((len(v), 1)), phase, truth["folds"])
            check(gain[0], score, key + " gradient gain")


def run(root=OUT, inputs=INPUTS):
    manifest = json.loads((root / "provenance.json").read_text())
    replay = manifest["input_replay"]
    pooled = manifest["luminal_replay"]
    for directory, files in [(inputs, replay), (inputs.parent / "luminal/inputs", pooled)]:
        for name, digest in files.items():
            if sha256(directory / name) != digest:
                raise ValueError("Regenerated file differs: " + str(directory / name))
    design = json.loads((inputs / "cap.json").read_text())
    frames = {
        name: pd.read_csv(root / f"{name}.csv") for name in ["inputs", "simulation", "prostate", "markers", "anchors"]
    }
    totals = Counter()
    with np.load(root / "estimates.npz") as est:
        for row in frames["inputs"].itertuples():
            key = row.task
            if replay[key + ".npz"] != row.feature_sha or replay[key + ".truth.npz"] != row.label_sha:
                raise ValueError("Different input for " + key)
            with np.load(inputs / f"{key}.truth.npz") as raw:
                truth = dict(raw)

            def subset(name, task=key):
                return frames[name][frames[name].task == task]

            if key.startswith("cap_"):
                table = subset("markers")
                anchors = subset("anchors").set_index(["method", "scale", "adjustment"], verify_integrity=True)
                with np.load(inputs / f"{key}.npz") as features:
                    validate_fold(key, table, anchors, design, dict(features), truth, est)
                totals["marker rows"] += len(table)
            elif key.startswith("prostate_"):
                table = subset("prostate")
                validate_stage(key, table, truth, est)
                totals["stage scores"] += len(table)
            elif "arc" in truth and not key.startswith("shuffle_"):
                table = subset("simulation")
                validate_sim(key, table, truth, est)
                totals["gradient scores"] += len(table)
    print("Verified", len(replay) + len(pooled), "input files and", dict(totals))


if __name__ == "__main__":
    run()
