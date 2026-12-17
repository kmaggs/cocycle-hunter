"""Score and verify the paired luminal-composition check separately from the primary tests."""

import gzip
import json
from contextlib import ExitStack

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .audit import blinded, diagnostics, identifier_hashes, read_fit, require, source_set
from .evaluate import write_csv
from .luminal import METHODS
from .phase_metrics import circular_agreement, order_to_phase
from .recheck import check, order, stage_triples
from .run import MOUSE, tasks
from .storage import HERE, INPUTS, OUT, ROOT, save_npz, sha256, write_json

DEST = OUT / "luminal"
KEYS = [k for g in MOUSE for k in tasks(g)]
READOUTS = (*METHODS, "pc1")


def returns(phase, stage):
    v = [np.angle(np.exp(1j * phase[stage == i]).mean()) for i in (0, 4, 10)]
    return abs(np.angle(np.exp(1j * (v[1] - v[0])))) - abs(np.angle(np.exp(1j * (v[2] - v[0]))))


def contrast(phase_l1, phase_mixed, stage, keep, linear=False):
    """Calculate spacing before omission, and rerank only for the order comparison."""
    a = order(phase_l1, linear)
    b = order(phase_mixed, linear)
    base = stage_triples(a, stage)
    mixed = stage_triples(b, stage)
    held_a = stage_triples(a[keep], stage[keep])
    held_b = stage_triples(b[keep], stage[keep])
    out = {
        "l1": base,
        "pooled": mixed,
        "delta": mixed - base,
        "l1_shared": held_a,
        "pooled_shared": held_b,
        "shared_delta": held_b - held_a,
        "omission_delta": held_b - mixed,
    }
    if linear:
        out["shared_abs_spearman"] = abs(spearmanr(phase_l1[keep], phase_mixed[keep]).statistic)
    else:
        out["shared_rank_agreement"] = circular_agreement(phase_l1[keep], phase_mixed[keep])
        before, after = returns(a, stage), returns(b, stage)
        native = stage_triples(phase_l1, stage)
        native_mixed = stage_triples(phase_mixed, stage)
        native_before = returns(phase_l1, stage)
        native_after = returns(phase_mixed, stage)
        native_shared = stage_triples(phase_l1[keep], stage[keep])
        native_mixed_shared = stage_triples(phase_mixed[keep], stage[keep])
        out.update(
            return_l1=before,
            return_pooled=after,
            return_delta=after - before,
            return_l1_shared=returns(a[keep], stage[keep]),
            return_pooled_shared=returns(b[keep], stage[keep]),
            native_l1=native,
            native_pooled=native_mixed,
            native_delta=native_mixed - native,
            native_return_l1=native_before,
            native_return_pooled=native_after,
            native_return_delta=native_after - native_before,
            native_shared_delta=native_mixed_shared - native_shared,
            native_omission_delta=native_mixed_shared - native_mixed,
        )
    return out


def collect():
    """Abstain from paired reporting if any member of a pair failed."""
    design = json.loads((INPUTS / "luminal.json").read_text())
    require(set(design["inputs"]) == set(KEYS), "pooled input design")
    design["preparation_code"] = {
        s: sha256(HERE / (s + ".py")) for s in ["luminal", "geo_counts", "prostate", "storage"]
    }
    refs, est, losses, records, diagnostic = {}, {}, {}, [], []
    for key in KEYS:
        _, truth, signatures = blinded(key)
        guard = design["inputs"][key]
        require(
            guard["features"] == signatures["inputs"] and guard["labels"] == signatures["truth_sha"],
            key + " panel files",
        )
        refs[key + "__id"] = identifier_hashes(truth["ids"])
        for field in ["stage", "library", "subtype", "genes", "excluded_genes"]:
            refs[f"{key}__{field}"] = truth[field]
        for m in METHODS:
            obj, result = read_fit(key, m, signatures)
            records.append(obj)
            diagnostic.append({"panel": key.rsplit("_", 1)[0], **diagnostics(obj, result)})
            if result is None:
                continue
            prefix = f"{key}__{m}"
            for field in ("phase", "linear", "initial", "order", "lifetimes", "harmonics", "harmonics_sd"):
                if field in result:
                    est[prefix + "__" + field] = result[field]
            if "losses" in result:
                losses[prefix] = result["losses"]
    DEST.mkdir(parents=True, exist_ok=True)
    write_json(DEST / "design.json", design)
    meta = json.dumps(records, sort_keys=True, allow_nan=False).replace(str(ROOT), ".").replace(str(ROOT.home()), "~")
    with gzip.GzipFile(str(DEST / "fit_records.json.gz"), "wb", mtime=0) as stream:
        stream.write(meta.encode())
    write_csv(DEST / "fits.csv", pd.DataFrame(diagnostic))
    require(all(r["status"] == "ok" for r in records), "review failed pooled fits")
    save_npz(DEST / "estimates.npz", **est)
    save_npz(DEST / "references.npz", **refs)
    save_npz(DEST / "losses.npz", **losses)


def paired_scores(ref, est, alt, fit, design, measurements):
    rows, denominators = [], []
    shares = pd.DataFrame(design["libraries"]).sort_values(["draw", "stage", "library"]).reset_index(drop=True)
    require(len(shares) == 22 * 20 and not shares.duplicated(["draw", "stage", "library"]).any(), "library coverage")
    for key in KEYS:
        panel, number = key.rsplit("_", 1)
        draw = int(number)
        s = shares[shares.draw == draw]
        x, y = ref[key + "__id"], alt[key + "__id"]
        stage, lib, sub = [alt[f"{key}__{field}"] for field in ("stage", "library", "subtype")]
        keep = sub == 1
        require(len(x) == len(y) == len(set(x)) == len(set(y)) == 1100, key + " paired denominator")
        require(np.array_equal(x == y, keep) and set(x) & set(y) == set(x[keep]), key + " coupled rows")
        require(
            np.array_equal(stage, ref[key + "__stage"]) and np.array_equal(lib, ref[key + "__library"]), key + " strata"
        )
        require(np.isin(sub, [1, 2, 3]).all(), key + " subtype")
        strata = stage * 2 + lib - 1
        for i in (1, 2, 3):
            check(np.bincount(strata[sub == i], minlength=22), s[f"selected_l{i}"].to_numpy(), key + " distribution")
        check(np.bincount(strata[~keep], minlength=22), s.exchanged, key + " replacements")
        other = "prostate_" + number
        require(
            np.array_equal(alt[other + "__id"], y) and np.array_equal(alt[other + "__subtype"], sub), key + " same draw"
        )
        g, h = set(ref[key + "__genes"]), set(alt[key + "__genes"])
        require(
            g.union(ref[key + "__excluded_genes"]) == h.union(alt[key + "__excluded_genes"]), key + " gene universe"
        )
        shared = {"panel": panel, "task": key, "draw": draw}
        denominators.append(
            {
                **shared,
                "l1_cells": len(x),
                "pooled_cells": len(y),
                "shared": int(keep.sum()),
                "l2": int((sub == 2).sum()),
                "l3": int((sub == 3).sum()),
                "l1_genes": len(g),
                "pooled_genes": len(h),
                "removed": "|".join(sorted(g - h)),
                "added": "|".join(sorted(h - g)),
            }
        )
        for method in READOUTS:
            m = "pca" if method == "pc1" else method
            linear = method in ("pc1", "dpt")
            field = "linear" if linear else "phase"
            tag = f"{key}__{m}__{field}"
            comp = contrast(est[tag], fit[tag], stage, keep, linear)
            check(comp["l1"], measurements.at[(key, method, "rank"), "triplets"], key + " baseline")
            if not linear:
                check(comp["return_l1"], measurements.at[(key, method, "rank"), "contrast"], key + " baseline return")
                check(comp["native_l1"], measurements.at[(key, method, "native"), "triplets"], key + " native order")
                check(
                    comp["native_return_l1"],
                    measurements.at[(key, method, "native"), "contrast"],
                    key + " native return",
                )
            rows.append({**shared, "method": method, **comp})
    return pd.DataFrame(rows), pd.DataFrame(denominators), shares


def summary(table):
    rows = []
    for (p, m), b in table.groupby(["panel", "method"]):
        require(len(b) == b.draw.nunique() == 20, p + " " + m + " paired samples")
        row = {"panel": p, "method": m, "draws": len(b)}
        for k in [
            "l1",
            "pooled",
            "delta",
            "l1_shared",
            "pooled_shared",
            "shared_delta",
            "omission_delta",
            "return_l1",
            "return_pooled",
            "return_delta",
            "return_l1_shared",
            "return_pooled_shared",
            "native_l1",
            "native_pooled",
            "native_delta",
            "native_return_l1",
            "native_return_pooled",
            "native_return_delta",
            "native_shared_delta",
            "native_omission_delta",
        ]:
            if b[k].notna().any():
                require(np.isfinite(b[k]).all(), p + " " + m + " " + k)
                row[k] = b[k].mean()
                if k.endswith("delta"):
                    row[k + "_min"] = b[k].min()
                    row[k + "_max"] = b[k].max()
                    row[k + "_abs_mean"] = b[k].abs().mean()
        for k in ["shared_rank_agreement", "shared_abs_spearman"]:
            if b[k].notna().any():
                require(np.isfinite(b[k]).all(), p + " " + m + " " + k)
                row[k + "_median"] = b[k].median()
        rows.append(row)
    return pd.DataFrame(rows)


def calculate(store=False):
    """Derive all paired comparisons from public predictions and IDs."""
    design = json.loads((DEST / "design.json").read_text())
    for s, digest in design["preparation_code"].items():
        require(digest == sha256(HERE / (s + ".py")), "pooled source " + s)
    main = pd.read_csv(OUT / "inputs.csv").set_index("task", verify_integrity=True)
    scores = pd.read_csv(OUT / "prostate.csv")
    measurements = scores.set_index(["task", "method", "scale"], verify_integrity=True)
    with gzip.open(DEST / "fit_records.json.gz", "rt") as stream:
        logs = json.load(stream)
    manifest = {(x["task"], x["method"]): x for x in logs}
    fits = pd.read_csv(DEST / "fits.csv").set_index(["task", "method"], verify_integrity=True)
    require(
        len(logs) == len(manifest) and set(manifest) == set(fits.index) == {(k, m) for k in KEYS for m in METHODS},
        "pooled estimator coverage",
    )
    with ExitStack() as stack:
        ref, est, alt, fit, losses = [
            stack.enter_context(np.load(folder / file))
            for folder, file in [
                (OUT, "references.npz"),
                (OUT, "estimates.npz"),
                (DEST, "references.npz"),
                (DEST, "estimates.npz"),
                (DEST, "losses.npz"),
            ]
        ]
        for (key, method), obj in manifest.items():
            guard = design["inputs"][key]
            row = fits.loc[(key, method)]
            require(guard["parent_labels"] == main.at[key, "label_sha"], key + " original identities")
            require(
                obj["inputs"] == guard["features"] and obj["truth_sha"] == guard["labels"], key + " paired identities"
            )
            require(obj["sources"] == source_set(method) and obj["status"] == row.status == "ok", key + " source")
            require(obj["seed"] == row.seed == 500000 + int(key.rsplit("_", 1)[1]), key + " paired seed")
            require(
                obj["cells"] == row.cells == 1100 and obj["genes"] == row.genes == len(alt[key + "__genes"]),
                key + " shape",
            )
            tag = f"{key}__{method}"
            phase = fit[tag + ("__linear" if method == "dpt" else "__phase")]
            require(phase.shape == (1100,) and np.isfinite(phase).all(), tag + " estimate")
            if method == "scprisma":
                check(phase, order_to_phase(fit[tag + "__order"]), tag + " permutation")
            if method == "velocycle":
                for suffix in ("harmonics", "harmonics_sd"):
                    coeff = fit[tag + "__" + suffix]
                    require(coeff.shape == (3, row.genes) and np.isfinite(coeff).all(), tag + " Fourier coefficients")
                trace = losses[tag]
                require(np.isfinite(trace).all() and len(trace) == row.steps == 5000, tag + " SVI updates")
                check(np.median(trace[-500:]), row.loss_last_tenth, tag + " loss")
        pairs, denominators, shares = paired_scores(ref, est, alt, fit, design, measurements)
    expected = {"paired": pairs, "inputs": denominators, "libraries": shares, "summary": summary(pairs)}
    for name, frame in expected.items():
        path = DEST / (name + ".csv")
        if store:
            write_csv(path, frame)
        actual = pd.read_csv(path, keep_default_na=name != "inputs")
        pd.testing.assert_frame_equal(actual, frame, check_dtype=False, check_exact=False, atol=1e-9, rtol=1e-8)
    print("Verified", len(manifest), "pooled fits,", len(pairs), "paired readouts and", len(shares), "library samples")


def score():
    collect()
    calculate(store=True)


def verify():
    calculate()
