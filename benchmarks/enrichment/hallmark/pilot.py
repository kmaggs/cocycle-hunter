"""One paired development pilot, separate check draws and a descriptive transfer check."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from ...fitters import expression
from ...phase_metrics import circular_agreement
from ...pilot150.fresh import ARCHIVE, PANELS, generate
from ...storage import save_npz, sha256, write_json
from ..coverage import require
from .core import CACHE, DIMS, FILTERS, ROOT, SAMPLES, central_mask, pcs, persistence, phase_fit, smooth

DEVELOP = tuple(range(24001, 24017))
CHECK = tuple(range(24101, 24109))
CASES = (*PANELS, "disk", "inside")
BIO = ("androgen93", "early48", "early71")
DEST = ROOT / "pilot"
FOLDER = CACHE / "pilot"
NEG = ("arc", "shuffle", "gradient_noise", "disk")
PAIRS = (("cycle", "shuffle"), ("cycle", "arc"), ("mixed", "gradient_noise"))


def model(seed, case):
    path = ARCHIVE / f"{seed}.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    require(receipt["sha256"] == sha256(path) and receipt["seed"] == seed, "Changed simulation")
    if case in PANELS:
        with np.load(path) as f:
            c = f[case]
            a = expression(c, c.sum(1))
            theta = f["true"].astype(float) if case in ("cycle", "mixed") else None
        return a, theta, np.zeros(len(c), bool)
    rng = np.random.default_rng([seed, 712])
    n = 600
    theta = rng.uniform(0, 2 * np.pi, n)
    deep = np.zeros(n, bool)
    if case == "disk":
        radius = np.sqrt(rng.random(n))
    elif case == "inside":
        radius = 1 + rng.normal(0, 0.06, n)
        deep[rng.choice(n, 18, replace=False)] = True
        radius[deep] = 0.5 * np.sqrt(rng.random(18))
    else:
        raise ValueError(case)
    return np.column_stack((radius * np.cos(theta), radius * np.sin(theta), rng.normal(0, 0.04, (n, 3)))), None, deep


def transfer(draw, case):
    with np.load(CACHE / "transfer.npz") as f:
        a = f[f"{case}_{draw}"]
    require(a.shape == (1100, int("".join(c for c in case if c.isdigit()))), "Wrong transfer data")
    return a, None, np.zeros(len(a), bool)


def one(job):
    seed, case = job
    a, theta, deep = transfer(seed, case) if case in BIO else model(seed, case)
    basis = pcs(a)
    require(basis.shape[1] == 5, "Rank-deficient pilot")
    sizes = {"cells": len(a), "features": a.shape[1]}
    arrays = {"pc": basis, "interior": deep}
    if theta is not None:
        arrays["truth"] = theta
    rows = []
    for d in DIMS:
        base = basis[:, :d].copy()
        raw, _ = smooth(base, "none")
        center = central_mask(raw)
        for filt in FILTERS:
            prefix = f"d{d}_{filt}_"
            x, ix = smooth(base, filt, raw)
            h, stats = persistence(x)
            arrays.update({prefix + "x": x, prefix + "ids": ix, prefix + "h": h.astype(np.float32)})
            np.testing.assert_array_equal(h, arrays[prefix + "h"])
            row = {
                "seed": seed,
                "case": case,
                "pcs": d,
                "trim": filt,
                **sizes,
                **stats,
                "central": int(center.sum()),
                "central_removed": int(center.sum() - center[ix].sum()),
                "known_removed": int(deep.sum() - deep[ix].sum()),
            }
            if theta is not None:
                fit, why = phase_fit(x, h)
                ok = np.zeros(len(x), bool) if fit is None else fit["support"]
                value = 0.0
                if fit is not None:
                    phi = fit["phase"]
                    arrays[prefix + "phase"] = phi
                    arrays[prefix + "trace"] = fit["trace"]
                    value = circular_agreement(2 * np.pi * phi[ok], theta[ix][ok], ranks=True)
                row.update(
                    phase_status=why,
                    agreement=value if fit is not None else np.nan,
                    coverage=ok.sum() / len(a),
                    recovery=value * ok.sum() / len(a),
                )
            rows.append(row)
    save_npz(FOLDER / f"{case}_{seed}.npz", **arrays)
    return rows


def fraction(x, y):
    comp = x[:, None] - y
    return float((np.sum(comp > 0) + 0.5 * np.sum(comp == 0)) / comp.size)


def summaries(df):
    rows = []
    for (d, f), g in df.groupby(["pcs", "trim"]):
        cs = {name: t.ring.to_numpy() for name, t in g.groupby("case")}
        row = {"pcs": int(d), "trim": f, **{c: float(np.median(r)) for c, r in cs.items()}}
        if "cycle" in cs:
            sep = [fraction(cs[x], cs[y]) for x, y in PAIRS]
            row.update(vs_shuffle=sep[0], vs_arc=sep[1], vs_gradient_noise=sep[2], minimum_auc=min(sep))
            for name in ("cycle", "mixed"):
                row[name + "_recovery"] = float(g.loc[g.case == name, "recovery"].median())
            row["min_recovery"] = min(row["cycle_recovery"], row["mixed_recovery"])
            for name in NEG:
                row[name + "_p90"] = float(np.quantile(cs[name], 0.9))
            row["interior_removed_fraction"] = g.loc[g.case == "inside", "known_removed"].sum() / (
                18 * len(cs["inside"])
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["pcs", "trim"]).reset_index(drop=True)


def choose(table):
    t = table[table.trim == "none"].set_index("pcs")
    close = t[t.minimum_auc >= t.minimum_auc.max() - 0.03 - 1e-12]
    choices = close[close.min_recovery >= close.min_recovery.max() - 0.03 - 1e-12]
    d = next(k for k in (3, 2, 5) if k in choices.index)
    ref = t.loc[d]
    valid = []
    audit = []
    for row in table[table.pcs == d].to_dict("records"):
        f = row["trim"]
        if f == "none":
            continue
        change = float(row["minimum_auc"] - ref.minimum_auc)
        phase = min(float(row[k + "_recovery"] - ref[k + "_recovery"]) for k in ("cycle", "mixed"))
        rise = max(float(row[k + "_p90"] - ref[k + "_p90"]) for k in NEG)
        passed = bool(change >= 0.03 - 1e-12 and phase >= -0.03 - 1e-12 and rise <= 0.02 + 1e-12)
        audit.append(
            {
                "trim": f,
                "minimum_auc_change": change,
                "worst_phase_change": phase,
                "max_negative_p90_increase": rise,
                "eligible": passed,
            }
        )
        if passed:
            valid.append((-change, int(f[-2:]), f.startswith("pre"), f))
    filt = min(valid)[-1] if valid else "none"
    return {"pcs": d, "trim": filt, "checks": audit}


def run(which, workers):
    DEST.mkdir(exist_ok=True)
    if which == "check":
        require((DEST / "choice.json").exists(), "Freeze the development choice before checking")
    seeds = {"develop": DEVELOP, "check": CHECK, "transfer": SAMPLES[:3]}[which]
    cases = BIO if which == "transfer" else CASES
    jobs = list(product(seeds, cases))
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(one, jobs), 1):
            rows.extend(r)
            if i % len(cases) == 0:
                print(which, i, len(jobs), flush=True)
    t = pd.DataFrame(rows)
    require(
        len(t) == len(jobs) * len(DIMS) * len(FILTERS) and not t.duplicated(["seed", "case", "pcs", "trim"]).any(),
        "Missing fits",
    )
    path = DEST / f"{which}.csv"
    t.to_csv(path, index=False)
    summary = summaries(t)
    summary.to_csv(DEST / f"{which}-summary.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)
    if which == "develop":
        picked = choose(summary)
        picked["plan"] = sha256(DEST / "plan-as-run.txt")
        picked["draw_table"] = sha256(path)
        print(picked, flush=True)
        lock = DEST / "choice.json"
        if lock.exists():
            require(json.loads(lock.read_text()) == picked, "Existing pilot choice differs")
        else:
            write_json(lock, picked)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["generate", "develop", "check", "transfer"])
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.step == "generate":
        for seed in (*DEVELOP, *CHECK):
            generate(seed)
    else:
        run(args.step, args.workers)
