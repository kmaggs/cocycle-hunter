"""Release checks for the numerical tables. These run on a checkout without the local ZIP."""

import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..storage import ROOT, sha256, write_json
from . import confirmation, fresh, replication, ring, tables
from .generate import EVALUATION
from .jobs import DIFFUSION
from .records import require
from .tables import OUT

MODULE = Path(__file__).resolve().parent


def read(name):
    return tables.read(name + ".csv")


def signatures():
    checked = {}
    for filename in ("plans.sha256", "implementation.sha256"):
        for line in (MODULE / filename).read_text().splitlines():
            digest, path = line.split("  ")
            require(
                sha256(ROOT / path) == digest,
                "Source changed, invalidate cached fits and rerun before claiming reproduction. " + path,
            )
            checked[path] = digest
    return checked


def test_catalog():
    for split, seeds, panels, methods in (
        ("reanalysis", ring.SEEDS, replication.ORDER, ring.METHODS),
        ("evaluation", EVALUATION, replication.ORDER, (DIFFUSION,)),
        ("confirmation", fresh.DRAWS, fresh.PANELS, confirmation.METHODS),
    ):
        for seed in seeds:
            for panel in panels:
                for method in methods:
                    yield split, str(seed), panel, method


def key(record):
    return tuple(record[k] for k in ("split", "seed", "panel", "method"))


def check_permutations():
    tested = read("ring_by_draw")
    rows = {key(r): r for r in tested}
    require(set(rows) == set(test_catalog()) and len(tested) == len(rows) == 2900, "Incomplete test grid")
    done = set()
    rates = defaultdict(list)
    with gzip.open(OUT / "permutation_scores.csv.gz", "rt", newline="") as data:
        for record in csv.DictReader(data):
            k = key(record)
            require(k in rows and k not in done, k)
            done.add(k)
            row = rows[k]
            obs = float(record["observed"])
            scores = [float(record[f"shuffle_{i:02d}"]) for i in range(1, 100)]
            require(np.isfinite([obs, *scores]).all() and float(row["ring"]) == obs, k)
            c = sum(v >= obs for v in scores)
            positive = c <= 4
            require(int(row["permutations"]) == 99 and int(row["at_least_observed"]) == c, k)
            require(float(row["p"]) == (1 + c) / 100 and int(row["positive"]) == positive, k)
            require(int(row["genes"]) == (300 if row["panel"] in ("mixed", "gradient_noise") else 150), k)
            require(int(row["cells"]) == (3000 if row["split"] == "evaluation" else 600), k)
            rates[(k[0], k[2], k[3])].append(positive)
    require(done == set(rows), "Missing score vectors")
    summary = read("ring_summary")
    require(len(summary) == len(rates) == 45, "Missing summary blocks")
    for r in summary:
        data = rates.pop((r["split"], r["panel"], r["method"]))
        require(sum(data) == int(r["calls"]) and len(data) == int(r["draws"]), r)
        # Recreate the Wilson limits directly, separately from the SciPy routine in tables.
        n, y, z = len(data), sum(data) / len(data), 1.959963984540054
        centre = (y + z**2 / (2 * n)) / (1 + z**2 / n)
        half_width = z / (1 + z**2 / n) * (y * (1 - y) / n + z**2 / (4 * n**2)) ** 0.5
        np.testing.assert_allclose(
            [float(r["fraction"]), float(r["wilson_lower"]), float(r["wilson_upper"])],
            [y, centre - half_width, centre + half_width],
            rtol=0,
            atol=1e-13,
        )
    require(
        [
            sum(
                int(r["positive"])
                for r in tested
                if r["split"] == "reanalysis" and r["method"] == "base" and r["panel"] == p
            )
            for p in replication.ORDER
        ]
        == [1, 1, 2, 0],
        "Prior paper table changed",
    )
    for split, table in (
        ("reanalysis", "reanalysis"),
        ("evaluation", "replication"),
        ("confirmation", "independent/rates"),
    ):
        require([r for r in summary if r["split"] == split] == read(table), table)
    require([r for r in tested if r["split"] == "confirmation"] == read("independent/calls"), "Standalone calls differ")
    with (
        gzip.open(OUT / "independent/permutation_scores.csv.gz", "rt", newline="") as f,
        gzip.open(OUT / "permutation_scores.csv.gz", "rt", newline="") as g,
    ):
        require(
            list(csv.DictReader(f)) == [r for r in csv.DictReader(g) if r["split"] == "confirmation"],
            "Unmatched reference streams",
        )
    extra = read("local_vs_mean")
    require(len(extra) == 5 and {r["panel"] for r in extra} == set(fresh.PANELS), "Smoothing diagnostic missing")
    for row in extra:
        require((row["method"], row["reference"]) == (confirmation.STRONG, confirmation.MEAN), row)
        row["base_only"] = row.pop("mean_only")
    for r in read("ring_pairs") + extra:
        methods = (r["method"], r["reference"])
        counts = Counter(
            tuple(int(rows[r["split"], str(s), r["panel"], m]["positive"]) for m in methods)
            for s in (ring.SEEDS if r["split"] == "reanalysis" else fresh.DRAWS)
        )
        for name, klass in [("both", (1, 1)), ("base_only", (0, 1)), ("method_only", (1, 0)), ("neither", (0, 0))]:
            require(counts[klass] == int(r[name]), r)
        np.testing.assert_allclose(
            float(r["mean"]), (counts[(1, 0)] - counts[(0, 1)]) / sum(counts.values()), atol=1e-12
        )
    require(
        [r for r in read("ring_pairs") if r["split"] == "confirmation"] == read("independent/differences"),
        "Different paired comparisons",
    )
    example_rows = read("ring_examples")
    successes = [
        s
        for s in fresh.DRAWS
        if all(
            bool(int(rows["confirmation", str(s), g, confirmation.STRONG]["positive"])) == (g in ("cycle", "mixed"))
            for g in fresh.PANELS
        )
    ]
    require(len(example_rows) == len(fresh.DRAWS), "Missing illustration candidates")
    for row, seed in zip(example_rows, fresh.DRAWS):
        require(int(row["seed"]) == seed, row)
        require(int(row["all_five_correct"]) == (seed in successes), row)
        require(int(row["first_correct"]) == (seed == min(successes)), row)
    return len(tested)


def check_phases():
    raw = read("phase_by_draw")
    summary = read("phase_summary")
    require(len(raw) == len({key(r) for r in raw}), "Duplicate phase")
    status = Counter()
    for r in summary:
        matched = [x for x in raw if (x["split"], x["panel"], x["method"]) == (r["split"], r["panel"], r["method"])]
        expect = {"internal": 19, "evaluation": 20, "confirmation": 100}[r["split"]]
        require(len(matched) == int(r["draws"]) == expect, r)
        require(sum(not x["native"] for x in matched) == int(r["missing_phase"]), r)
        for field in ("native", "rank", "leakage", "support", "arc90"):
            vals = [float(x[field]) for x in matched if x[field]]
            if vals:
                np.testing.assert_allclose(np.mean(vals), float(r[field]), atol=1e-13, rtol=1e-13)
        status[r["split"]] += len(matched)
    require(sum(status.values()) == len(raw), "Phase summary incomplete")
    expected = {(str(s), p, m) for s in fresh.DRAWS for p in ("cycle", "mixed") for m in confirmation.METHODS}
    require(
        {(r["seed"], r["panel"], r["method"]) for r in raw if r["split"] == "confirmation" and r["engine"] != "polar"}
        == expected,
        "Missing small-panel phase",
    )
    for r in read("illustrations") + read("illustrations_600"):
        split = r.get("split", "confirmation")
        method = r.get("method", confirmation.STRONG)
        matched = {
            int(t["seed"]): float(t["native"])
            for t in raw
            if (t["split"], t["panel"], t["method"]) == (split, r["panel"], method)
        }
        target = min(matched.values()) if r["criterion"] == "weakest" else np.median(list(matched.values()))
        require(min(matched, key=lambda seed: (abs(matched[seed] - target), seed)) == int(r["seed"]), r)
    projected = read("projections_600_by_draw")
    require(len(projected) == 4000, "Incomplete projection comparison")
    grid = {(r["panel"], r["seed"], r["method"], r["projection"]): r for r in projected}
    require(len(grid) == len(projected), "Duplicate projection")
    fitted = {key(r): r for r in raw if r["split"] == "confirmation"}
    for row in read("projection_600_summary"):
        values = []
        for seed in fresh.DRAWS:
            x = grid[row["panel"], str(seed), row["method"], row["projection"]]
            require(x["axes"] in ("12", "13", "23"), x)
            ref = grid[row["panel"], str(seed), row["method"], x["axes"]]
            if row["projection"] == "12":
                ref = fitted["confirmation", str(seed), row["panel"], "polar_" + row["method"]]
            for k in ("native", "rank", "leakage"):
                require(x[k] == ref[k], x)
            values.append(float(x["native"]))
        np.testing.assert_allclose(np.mean(values), float(row["native"]), rtol=1e-13)
    for r in read("projection_600_pairs"):
        field = r["measure"]
        difference = np.array(
            [
                float(fitted["confirmation", str(seed), r["panel"], r["target"]][field])
                - float(grid[r["panel"], str(seed), r["method"], r["projection"]][field])
                for seed in fresh.DRAWS
            ]
        )
        np.testing.assert_allclose(difference.mean(), float(r["mean"]), rtol=1e-13)
        require(int(r["better"]) == sum(difference < 0 if field == "leakage" else difference > 0), r)
    return {
        "phase_rows": dict(status),
        "projection_rows_600": len(grid),
        "missing": sum(not row["native"] for row in raw),
    }


def check_calibration():
    data = read("calibration_by_draw")
    calls = [r for r in data if r["split"] == "evaluation"]
    require(len(calls) == 300 and len(data) == 690, "Incomplete calibration")
    for r in read("calibration_summary"):

        def relevant(x, r=r):
            return x["method"] == r["method"] and x["genes"] == r["genes"]

        groups = defaultdict(list)
        for x in data:
            if x["split"] == "calibration" and relevant(x):
                groups[x["panel"]].append(float(x["ring"]))
        require(len(groups) == 2 and all(len(v) == 39 for v in groups.values()), r)
        threshold = max(sorted(v, reverse=True)[1] for v in groups.values())
        require(threshold == float(r["cutoff"]), r)
        panel = [x for x in calls if relevant(x) and x["panel"] == r["panel"]]
        require(len(panel) == 20 and sum(float(x["ring"]) > threshold for x in panel) == int(r["positive"]), r)
    precision = read("precision_calls")
    require(len(precision) == 300, "Incomplete count precision check")
    return sum(r["call_original"] != r["call_int32"] for r in precision)


def verify():
    sources = signatures()
    total = check_permutations()
    stats = check_phases()
    changed = check_calibration()
    replay = read("ripser_replay")
    require(len(replay) == 10 and all(int(x["diagrams_matched"]) == 100 for x in replay), "Incomplete direct replay")
    files = {
        p.relative_to(OUT).as_posix(): sha256(p)
        for p in sorted(OUT.rglob("*"))
        if p.is_file() and p.suffix in (".csv", ".gz", ".tex")
    }
    return {
        "tables": files,
        "sources": sources,
        "tests": total,
        "observed_and_shuffled": 100 * total,
        "direct_replay_diagrams": sum(int(x["diagrams_matched"]) for x in replay),
        "calibration_changes_after_integer_storage": changed,
        **stats,
    }


if __name__ == "__main__":
    result = verify()
    write_json(tables.OUT / "verification.json", result)
    print({k: v for k, v in result.items() if k not in ("tables", "sources")})
