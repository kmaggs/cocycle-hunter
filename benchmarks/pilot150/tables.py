"""Recompute empirical comparisons from stored fits, including failures and all shuffles."""

import argparse
import csv
import gzip
import io
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from ..statistics import bootstrap_means
from . import confirmation, fresh, records, ring
from .gallery import FOLDER
from .generate import CALIBRATION, EVALUATION
from .jobs import DIFFUSION, ISOLATED, MEAN, PRIMARY
from .records import require

OUT = FOLDER / "tables"
PHASE = ("native", "rank", "arc90", "leakage", "leakage_native", "support", "isolated", "ratio", "ring")
POSITIVE = ("cycle", "mixed")


def write(name, rows):
    rows = list(rows)
    require(len(rows) > 0, name)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    s = io.StringIO(newline="")
    table = csv.DictWriter(s, fields, lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    dest = OUT / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = s.getvalue().encode()
    if name.endswith(".gz"):
        data = gzip.compress(data, mtime=0)
    dest.write_bytes(data)
    print("Wrote", name, len(rows), flush=True)


def read(name):
    with (OUT / name).open(newline="") as s:
        return list(csv.DictReader(s))


def group(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    for key, recs in groups.items():
        yield dict(zip(fields, key)), recs


def summaries(rows):
    for key, subset in group(rows, "split", "cells", "panel", "genes", "method"):
        require(len({r["seed"] for r in subset}) == len(subset), key)
        rec = {**key, "draws": len(subset)}
        if key["panel"] in POSITIVE:
            rec["missing_phase"] = sum(r.get("native") is None for r in subset)
        for name in PHASE:
            values = [r[name] for r in subset if r.get(name) is not None]
            if values:
                rec[name] = np.mean(values)
                if name in ("native", "leakage", "support", "ring"):
                    rec[name + "_min"], rec[name + "_max"] = min(values), max(values)
        yield rec


def phase_pairs(rows):
    for key, subset in group(rows, "split", "cells", "panel", "genes"):
        if key["panel"] not in POSITIVE or key["split"] == "development":
            continue
        by_method = defaultdict(dict)
        for r in subset:
            by_method[r["method"]][r["seed"]] = r
        targets = (
            (PRIMARY, DIFFUSION, MEAN)
            if key["cells"] == 3000
            else (confirmation.STRONG, confirmation.MEAN, confirmation.DIFFUSION)
        )
        for target in targets:
            if target not in by_method:
                continue
            for reference in sorted(by_method):
                if target == reference:
                    continue
                test, ref = by_method[target], by_method[reference]
                require(test.keys() == ref.keys(), key)
                for field in ("native", "rank", "leakage"):
                    if field == "leakage" and key["panel"] != "mixed":
                        continue
                    differences = np.array(
                        [
                            test[i][field] - ref[i][field]
                            for i in sorted(ref)
                            if test[i].get(field) is not None and ref[i].get(field) is not None
                        ]
                    )
                    if len(differences) < 2:
                        continue
                    yield {
                        **key,
                        "method": target,
                        "reference": reference,
                        "measure": field,
                        "planned_pairs": len(ref),
                        "pairs": len(differences),
                        **bootstrap_means(differences),
                        "better": int(((differences < 0) if field == "leakage" else (differences > 0)).sum()),
                    }


def separate_controls(rows):
    for method in ("base", PRIMARY, DIFFUSION):
        fits = [r for r in rows if r["method"] == method and r["split"] == "internal"]
        truth = {r["seed"]: r["ring"] for r in fits if r["panel"] == "cycle"}
        for negative in ("shuffle", "arc"):
            control = {r["seed"]: r["ring"] for r in fits if r["panel"] == negative}
            require(len(control) == len(truth) == 19 and control.keys() == truth.keys(), method)
            delta = np.array([truth[i] - control[i] for i in sorted(truth)])
            yield {
                "method": method,
                "positive": "cycle",
                "comparison": negative,
                "larger": int((delta > 0).sum()),
                "lowest_positive": min(truth.values()),
                "highest_control": max(control.values()),
                **bootstrap_means(delta),
            }


def calibrated(rows, *, include_controls=True):
    calibration = [r for r in rows if r["split"] in ("calibration", "evaluation") and r.get("ring") is not None]
    if include_controls:
        calibration.extend({**info, "ring": scores[0]} for info, scores in records.replicate_records(controls=True))
    for genes, methods, negatives, positive in [
        (150, ISOLATED, ("arc", "shuffle"), "cycle"),
        (300, (DIFFUSION,), ("gradient_noise", "noise300"), "mixed"),
    ]:
        for method in methods:
            subset = [r for r in calibration if r["method"] == method and r["genes"] == genes]
            require({r["panel"] for r in subset} == {*negatives, positive}, "Wrong calibration set")
            thresholds = {}
            for panel in negatives:
                control = {r["seed"]: r["ring"] for r in subset if r["split"] == "calibration" and r["panel"] == panel}
                require(set(control) == set(CALIBRATION), panel)
                thresholds[panel] = sorted(control.values())[-2]
            cutoff = max(thresholds.values())
            for row in subset:
                yield {k: row[k] for k in ("split", "seed", "panel", "genes", "method", "ring")} | {
                    "own_second_highest": thresholds.get(row["panel"]),
                    "cutoff": cutoff,
                    "positive": int(row["ring"] > cutoff) if row["split"] == "evaluation" else None,
                }


def calibration_summary(rows):
    for key, subset in group([r for r in rows if r["split"] == "evaluation"], "method", "panel", "genes"):
        require(len(subset) == 20 and set(EVALUATION) == {r["seed"] for r in subset}, key)
        yield {
            **key,
            "cutoff": subset[0]["cutoff"],
            "positive": sum(r["positive"] for r in subset),
            "draws": len(subset),
        }


def rate(k, n):
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return {"calls": k, "draws": n, "fraction": k / n, "wilson_lower": max(0, ci.low), "wilson_upper": min(1, ci.high)}


def ring_summaries(rows):
    for key, subset in group(rows, "split", "cells", "panel", "genes", "method"):
        expected = 100 if key["split"] == "confirmation" else 20
        require(len(subset) == len({r["seed"] for r in subset}) == expected, key)
        yield {
            **key,
            **rate(sum(r["positive"] for r in subset), len(subset)),
            "median_p": np.median([r["p"] for r in subset]),
            "median_ring": np.median([r["ring"] for r in subset]),
        }


def ring_pairs(rows, baseline="base"):
    for key, subset in group(rows, "split", "cells", "panel", "genes"):
        if key["split"] == "evaluation":
            continue
        reference = {r["seed"]: r["positive"] for r in subset if r["method"] == baseline}
        for method, sub in group(subset, "method"):
            if method["method"] == baseline:
                continue
            updated = {r["seed"]: r["positive"] for r in sub}
            require(updated.keys() == reference.keys(), key)
            differences = np.array([updated[i] - reference[i] for i in sorted(reference)])
            yield {
                **key,
                **method,
                "reference": baseline,
                "both": sum(updated[i] * reference[i] for i in updated),
                "method_only": int((differences > 0).sum()),
                "base_only": int((differences < 0).sum()),
                "neither": sum((1 - updated[i]) * (1 - reference[i]) for i in updated),
                **bootstrap_means(differences),
            }


def calls(trials):
    results = []
    permutations = []
    for info, scores in trials:
        p = ring.pvalue(scores)
        results.append(
            {
                **info,
                "ring": scores[0],
                "permutations": ring.N,
                "at_least_observed": int((scores[1:] >= scores[0]).sum()),
                "p": p,
                "positive": int(p <= 0.05),
            }
        )
        permutations.append(
            {**info, "observed": scores[0], **{f"shuffle_{i:02d}": scores[i] for i in range(1, ring.N + 1)}}
        )
    return results, permutations


def export(stage):
    if stage == "initial":
        fits = list(records.large_records(partitions={"development", "internal"}))
        write("development.csv", [r for r in fits if r["split"] == "development"])
        write("internal.csv", summaries([r for r in fits if r["split"] == "internal"]))
        write("internal_controls.csv", separate_controls(fits))
        return
    if stage == "reanalysis":
        paired, _ = calls(records.small_records())
        write("reanalysis.csv", ring_summaries(paired))
        return
    if stage in ("large", "all"):
        fits = list(records.large_records())
        write("fits_3000.csv", fits)
        replicated, _ = calls(records.replicate_records())
        write("replication.csv", ring_summaries(replicated))
        write("replication_by_draw.csv", replicated)
        cal = list(calibrated(fits))
        write("calibration_by_draw.csv", cal)
        write("calibration_summary.csv", calibration_summary(cal))
        heldout = [r for r in fits if r["split"] == "evaluation"]
        write("summary_3000.csv", summaries(heldout))
        write("paired_3000.csv", phase_pairs(heldout))
        if stage == "large":
            return
    from itertools import chain

    trials = chain(records.small_records(), records.replicate_records(), records.fresh_records())
    results, scores = calls(trials)
    require(
        len(results) == 320 + 80 + len(fresh.PANELS) * len(fresh.DRAWS) * len(confirmation.METHODS), "Missing benchmark"
    )
    write("ring_by_draw.csv", results)
    write("ring_summary.csv", ring_summaries(results))
    write("ring_pairs.csv", ring_pairs(results))
    smooth = [
        r for r in results if r["split"] == "confirmation" and r["method"] in (confirmation.MEAN, confirmation.STRONG)
    ]
    write(
        "local_vs_mean.csv",
        (
            {("mean_only" if k == "base_only" else k): v for k, v in row.items()}
            for row in ring_pairs(smooth, baseline=confirmation.MEAN)
        ),
    )
    write("permutation_scores.csv.gz", scores)
    phase = [r for r in fits if r["split"] in ("internal", "evaluation") and r["panel"] in POSITIVE]
    phase.extend(records.fresh_records(phase=True))
    write("phase_by_draw.csv", phase)
    write("phase_summary.csv", summaries(phase))
    write("phase_pairs.csv", phase_pairs(phase))
    flags = {(r["seed"], r["panel"], r["method"]): r["positive"] for r in results if r["split"] == "confirmation"}
    selected = [
        dict(r, positive=flags[r["seed"], r["panel"], r["method"]])
        for r in phase
        if r["split"] == "confirmation" and r["engine"] != "polar"
    ]
    write(
        "phase_by_call.csv",
        ({"positive": key["positive"], **s} for key, recs in group(selected, "positive") for s in summaries(recs)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["initial", "reanalysis", "large", "all"])
    export(parser.parse_args().stage)
