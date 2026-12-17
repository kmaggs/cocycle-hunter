"""Check the public results without downloading expression data or refitting a model."""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .audit import expected, require, source_set
from .full_ring import CONDITIONS
from .phase_metrics import TAU, circular_agreement, order_to_phase, rank_phase
from .ring_nulls import CONTROLS
from .run import CORE, GROUPS, HDF, MOUSE, tasks
from .sensitivity import PINNED
from .statistics import holm, triplet_score
from .storage import HERE, OUT, ROOT, sha256
from .summaries import summarize


def near(a, b, label):
    require(np.allclose(a, b, equal_nan=True, rtol=1e-8, atol=1e-9), label)


def check_rows(table, fields, target, name):
    actual = list(table[fields].itertuples(index=False, name=None))
    require(len(actual) == len(set(actual)) and set(actual) == set(target), name + " coverage")


def check_coverage(records, tables):
    """Require every successfully fitted arm to contribute every planned readout."""
    schemas = {
        "simulation": ["task", "method"],
        "anchors": ["task", "method", "scale", "adjustment"],
        "prostate": ["task", "method", "scale"],
        "failures": ["task", "method"],
        "filter": ["task", "representation"],
        "adapter": ["task"],
        "dependency_check": ["task"],
        "ring_tests": ["task"],
    }
    need = {name: set() for name in schemas}
    successes = {(r["task"], r["method"]) for r in records if r["status"] == "ok"}
    failed = {(r["task"], r["method"]) for r in records if r["status"] == "failed"}
    require(len(successes) + len(failed) == len(records), "fit status")
    need["failures"] = failed
    for key, name in successes:
        group = key.rsplit("_", 1)[0]
        if name == PINNED and (key, "velocycle") in successes:
            need["dependency_check"].add((key,))
        if group in HDF:
            if group == "cap" and all((key, k) in successes for k in ("velocycle", "velocycle_s", "velocycle_total")):
                need["adapter"].add((key,))
            for mode in ("native", "rank"):
                for adj in ("depth", "depth_prefix"):
                    need["anchors"].add((key, name, mode, adj))
        elif group in MOUSE:
            need["prostate"].add((key, name, "rank"))
            if name != "dpt":
                need["prostate"].add((key, name, "native"))
            if name == "pca":
                need["prostate"].add((key, "pc1", "rank"))
        elif name == "scprisma_filter":
            need["filter"].update({(key, "unfiltered"), (key, name)})
            need["filter"].update((key, k + "_residual") for k in CORE if (key, k) in successes)
        else:
            need["simulation"].add((key, name))
    need["ring_tests"] = {(f"{group}_{seed}",) for group in (*CONDITIONS, *CONTROLS) for seed in range(19001, 19021)}
    for name, fields in schemas.items():
        if need[name] or name in tables:
            check_rows(tables[name], fields, need[name], name)
    check_rows(
        tables["markers"][schemas["anchors"]].drop_duplicates(), schemas["anchors"], need["anchors"], "marker blocks"
    )
    check_rows(
        tables["stages"],
        [*schemas["prostate"], "index"],
        [(*key, i) for key in need["prostate"] for i in range(11)],
        "per-stage results",
    )
    switches = [p for p in need["simulation"] if p[0].startswith("switch_")]
    check_rows(
        tables["switch_genes"],
        ["task", "method", "gene"],
        [(*p, g) for p in switches for g in range(40)],
        "switch peaks",
    )
    stage_models = Counter((key.rsplit("_", 1)[0], m, mode) for key, m, mode in need["prostate"])
    check_rows(
        tables["stage_tests"],
        ["panel", "method", "scale"],
        [p for p, n in stage_models.items() if n >= 2],
        "shared permutation tests",
    )
    refits = defaultdict(list)
    for key, name, mode in need["prostate"]:
        if mode == "rank":
            group, draw = key.rsplit("_", 1)
            refits[group, name].append(int(draw))
    check_rows(
        tables["overlap"],
        ["panel", "method", "first", "second"],
        [(*k, a, b) for k, ids in refits.items() for a, b in combinations(sorted(ids), 2)],
        "overlapping refits",
    )


def check_marker_errors(tables, ref):
    """Rebuild each gene's primary spliced gain from out-of-fold errors alone."""
    ids = ["panel", "task", "method", "gene"]
    data = tables["markers"]
    subset = data[(data.scale == "rank") & (data.adjustment == "depth")]
    expected = subset.set_index(ids, verify_integrity=True).sort_index()
    errors = tables["marker_errors"]
    check_rows(errors, ids + ["cell_fold"], [(*key, i) for key in expected.index for i in range(5)], "cell folds")
    sums = errors[["depth_sse", "depth_phase_sse"]].to_numpy()
    require(np.isfinite(sums).all() and (sums >= 0).all(), "squared errors")
    for key, block in errors.groupby("task"):
        sizes = np.bincount(ref[key + "__folds"])
        require(len(sizes) == 5 and np.all(sizes > 0), key + " populated cell folds")
        require(np.array_equal(sizes[block.cell_fold], block.test_cells), key + " validation sizes")
    baseline = errors.groupby(["task", "gene", "cell_fold"]).depth_sse
    near(baseline.min(), baseline.max(), "common depth-only baseline")
    totals = errors.groupby(ids).sum(numeric_only=True).loc[expected.index]
    require((totals.depth_sse > 0).all(), "nonzero baseline error")
    near(totals.test_cells, expected.cells, "validation cells")
    near(1 - totals.depth_phase_sse / totals.depth_sse, expected.gain_s, "per-marker spliced gain")


def check_scores(records, est, ref, losses, tables):
    pairs = {(x["task"], x["method"]) for x in records}
    designed = {(key, m) for group in GROUPS for key in tasks(group) for m in expected(key)}
    skipped = set(tables["skipped"].task) if "skipped" in tables else set()
    require(skipped <= set(tasks("switch")), "skip status")
    check_coverage(records, tables)
    check_marker_errors(tables, ref)
    require(pairs == {v for v in designed if v[0] not in skipped} and len(pairs) == len(records), "campaign coverage")
    fits = tables["fits"].set_index(["task", "method"], verify_integrity=True)
    require(pairs == set(fits.index), "fit rows")
    inputs = tables["inputs"].set_index("task", verify_integrity=True)
    for obj in records:
        key, method = obj["task"], obj["method"]
        row = fits.loc[(key, method)]
        require(row.status == obj["status"] and row.seed == obj["seed"], key + " run identity")
        require(
            inputs.at[key, "feature_sha"] == obj["inputs"] and inputs.at[key, "label_sha"] == obj["truth_sha"],
            key + " common input",
        )
        require(obj["sources"] == source_set(method), key + " code")
        if obj["status"] != "ok":
            continue
        prefix = f"{key}__{method}"
        if method == "scprisma_filter":
            continue
        field = "linear" if method == "dpt" else "phase"
        v = est[prefix + "__" + field]
        require(v.shape == (row.cells,) and np.isfinite(v).all(), prefix)
        if method.startswith("scprisma"):
            require(np.array_equal(v, order_to_phase(est[prefix + "__order"])), prefix + " permutation")
        if method.startswith("velocycle"):
            for suffix in ("harmonics", "harmonics_sd"):
                coef = est[prefix + "__" + suffix]
                require(coef.shape == (3, row.genes) and np.isfinite(coef).all(), prefix + " Fourier coefficients")
            history = losses[prefix]
            require(len(history) == row.steps and np.isfinite(history).all(), prefix + " loss trace")
            near(np.median(history[-len(history) // 10 :]), row.loss_last_tenth, prefix + " loss summary")
    for row in tables["simulation"].itertuples():
        if np.isfinite(row.agreement):
            angle = est[f"{row.task}__{row.method}__phase"]
            known = ref[row.task + "__phase"]
            near(circular_agreement(angle, known), row.agreement, row.task + " rank agreement")
            near(circular_agreement(angle, known, ranks=False), row.native, row.task + " native agreement")
    for row in tables["prostate"].itertuples():
        name = "pca" if row.method == "pc1" else row.method
        linear = row.method in ("pc1", "dpt")
        v = est[f"{row.task}__{name}__{'linear' if linear else 'phase'}"]
        if row.scale == "rank":
            v = TAU * (rankdata(v) - 1) / len(v) if linear else rank_phase(v)
        stage = ref[row.task + "__stage"]
        z = np.array([np.mean(np.exp(1j * v[stage == s])) for s in range(11)])
        near(triplet_score(np.angle(z)), row.triplets, row.task + " stage ordering")
        if not linear:
            near(1 - np.mean(np.abs(z)), row.circular_variance, row.task + " variance")
            d = np.abs(np.angle(z[[4, 10]] / z[0]))
            near(d[0] - d[1], row.contrast, row.task + " return")
    for row in tables["ring_tests"].itertuples():
        null = ref[row.task + "__null"]
        require(np.isfinite(null).all() and len(null) == row.permutations == 99, row.task + " permutations")
        near((1 + int((null >= row.score).sum())) / 100, row.p, row.task + " upper tail")
    for row in tables["adapter"].itertuples():
        a, b = (row.task + "__" + m for m in ("velocycle", "velocycle_s"))
        if row.exact:
            for suffix in ("__initial", "__phase"):
                require(np.array_equal(est[a + suffix], est[b + suffix]), a + " paired phase")
            require(np.array_equal(losses[a], losses[b]), a + " paired loss")


def check_tables(tables, root):
    cfg = json.loads((root / "cap_design.json").read_text())
    targets = [x for fold in cfg["folds"] for x in fold]
    require(len(targets) == len(set(targets)) and not set(targets) & set(cfg["anchors"]), "validation targets")
    for (key, _, _, _), block in tables["markers"].groupby(["task", "method", "scale", "adjustment"]):
        require(sorted(block.gene) == sorted(cfg["panels"][key]["validation"]), key + " held-out targets")
    joint = tables["mixture_joint"]
    scores = tables["simulation"]
    for row in joint.itertuples():
        total = row.first_both + row.second_both + row.first_phase_only + row.first_gradient_only + row.ties
        subset = scores[scores.panel == row.panel]
        a = set(subset.loc[subset.method == row.first, "draw"])
        b = set(subset.loc[subset.method == row.second, "draw"])
        require(total == row.n == len(a & b), row.panel + " matched outcomes")
    for name, expected_table in summarize(tables).items():
        actual = tables[name]
        pd.testing.assert_frame_equal(
            actual, expected_table, check_dtype=False, check_exact=False, rtol=1e-7, atol=1e-9
        )
    tests = tables["stage_tests"]
    for row in tests.itertuples():
        x = tables["prostate"]
        block = x[(x.panel == row.panel) & (x.scale == row.scale) & (x.method == row.method)]
        require(row.panel in MOUSE and len(block) == row.draws, row.panel + " draws")
        near(block.triplets.mean(), row.agreement, row.panel + " mean")
        near((row.null_ge + 1) / (row.permutations + 1), row.p, row.panel + " tail")
    primary = tests.dropna(subset=["holm_4"])
    require(
        len(primary) == 4
        and set(primary.method) == set(CORE)
        and (primary.panel == "prostate").all()
        and (primary.scale == "rank").all(),
        "primary multiplicity family",
    )
    near(holm(primary.p), primary.holm_4, "corrected stage tests")
    exact = tables["prostate_exact"]
    hist = tables["exact_histogram"]
    check_rows(exact, ["method"], [(name,) for name in (*CORE, "pc1", "dpt")], "exact family")
    recorded = tests[(tests.panel == "prostate") & (tests.scale == "rank")].set_index("method")
    for row in exact.itertuples():
        near(row.agreement, recorded.loc[row.method, "agreement"], "exact observed")
        near(row.sampled_p, recorded.loc[row.method, "p"], "exact comparator")
        counts = hist[row.method].values
        require(counts.sum() == row.representatives == 1814400, "exact denominator")
        tail = counts[hist.agreement.values >= row.agreement - 1e-10].sum()
        near(tail / counts.sum(), row.exact_p, row.method + " exact tail")
        near(np.average(hist.agreement, weights=counts), row.null_mean, row.method + " exact null mean")
    four = exact.dropna(subset=["exact_holm_4"])
    require(set(four.method) == set(CORE), "exact multiplicity family")
    near(holm(four.exact_p), four.exact_holm_4, "corrected exact tests")


def check_provenance(tables, root):
    manifest = json.loads((root / "provenance.json").read_text())
    replay = manifest["input_replay"]
    scripts = manifest["scripts"]
    require(
        set(scripts) == {"simulate", "fibroblasts", "prostate", "geo_counts", "storage", "luminal"}, "input script list"
    )
    for script, digest in scripts.items():
        require(sha256(HERE / (script + ".py")) == digest, "input script " + script)
    for tool, count in [("scPrisma", 12), ("velocycle", 11)]:
        hashes = manifest["packages"][tool]["sha256"]
        require(len(hashes) == count and all(len(digest) == 64 for digest in hashes.values()), "installed " + tool)
    expected = {"cap.json", "prostate.json"}
    for r in tables["inputs"].itertuples():
        for file, digest in [(r.task + ".npz", r.feature_sha), (r.task + ".truth.npz", r.label_sha)]:
            require(replay[file] == digest, file + " input reconstruction")
            expected.add(file)
        if r.panel == "switch":
            expected.add(r.task + ".peaks.json")
    for k in ("cap", "prostate"):
        require(replay[k + ".json"] == sha256(root / (k + "_design.json")), k + " cohort specification")
    if "skipped" in tables:
        expected.update(key + ".skip.json" for key in tables["skipped"].task)
    require(set(replay) == expected, "reconstructed input file coverage")
    design = json.loads((root / "luminal/design.json").read_text())
    preparation = design.pop("preparation_code")
    require(preparation == {k: scripts[k] for k in ("luminal", "geo_counts", "prostate", "storage")}, "pooled scripts")
    encoded = (json.dumps(design, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    pooled = {"luminal.json": hashlib.sha256(encoded).hexdigest()}
    require(set(design["inputs"]) == {k for g in MOUSE for k in tasks(g)}, "pooled design coverage")
    for key, fields in design["inputs"].items():
        pooled[key + ".npz"] = fields["features"]
        pooled[key + ".truth.npz"] = fields["labels"]
        require(fields["parent_labels"] == replay[key + ".truth.npz"], key + " L1 reference")
    require(manifest["luminal_replay"] == pooled, "pooled input reconstruction")


def checksum_list(root):
    candidates = [
        *root.glob("*"),
        *(root / "luminal").glob("*"),
        *(root / "backend").glob("*"),
        *HERE.glob("*.py"),
        *HERE.glob("*.md"),
        *HERE.glob("*.html"),
        *HERE.glob("*.ipynb"),
        *HERE.glob("*.sh"),
        *(HERE / "panels").glob("*.tsv"),
        *HERE.glob("*.txt"),
        ROOT / "pyproject.toml",
        ROOT / "uv.lock",
        ROOT / "examples/Synthetic/lederer_utils.py",
        ROOT / "examples/Capolupo/data/regev_lab_cell_cycle_genes.txt",
        ROOT / "src/chunter/chunter.py",
        ROOT / "src/chunter/data_utils.py",
        *(HERE / "figures").glob("*"),
        *(HERE / "figures/embedding").glob("*"),
        *(HERE / "output/pdf").glob("*.pdf"),
        *(HERE / "output").glob("*.html"),
        *(HERE / "paper").glob("*.tex"),
    ]
    entries = []
    for path in sorted(candidates):
        if path.is_file() and not path.name.startswith(".") and path.name != "SHA256SUMS":
            entries.append(f"{sha256(path)}  {path.relative_to(ROOT)}\n")
    return "".join(entries)


def verify(root, record=False):
    tables = {p.stem: pd.read_csv(p, float_precision="round_trip") for p in root.glob("*.csv")}
    with gzip.open(root / "fit_records.json.gz", "rt") as f:
        records = json.load(f)
    with (
        np.load(root / "estimates.npz") as est,
        np.load(root / "references.npz") as ref,
        np.load(root / "losses.npz") as losses,
    ):
        check_scores(records, est, ref, losses, tables)
    check_tables(tables, root)
    check_provenance(tables, root)
    from .luminal_results import verify as verify_luminal
    from .viewer import verify_viewer

    require(root == OUT, "Use CHUNTER_OUT to select another results directory")
    verify_luminal()
    verify_viewer(root)
    if (root / "backend").exists():
        from .backend import verify as verify_backend

        verify_backend()
    checks = checksum_list(root)
    path = root / "SHA256SUMS"
    if record:
        path.write_text(checks)
    else:
        require(checks == path.read_text(), "release checksums")
    print("Verified", dict(Counter(obj["status"] for obj in records)), "and", len(checks.splitlines()), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Generate SHA256SUMS after a new build")
    verify(OUT, parser.parse_args().record)
