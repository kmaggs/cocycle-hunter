"""Time labels enter only at evaluation. Operate on entire stage labels for inference."""

from itertools import combinations

import numpy as np
from scipy.stats import rankdata, spearmanr

from .phase_metrics import TAU, circular_agreement, rank_phase
from .statistics import triplet_score, triplet_signs, wrap

STAGES = ("Intact", "C1", "C7", "C14", "C28", "R1", "R2", "R3", "R7", "R14", "R28")


def directions(z):
    if np.any(np.abs(z) <= 1e-12):
        raise ValueError("Undefined stage direction at zero mean resultant length")
    return np.angle(z)


def combined(z, stage, library):
    pools = []
    for s in range(len(STAGES)):
        for k in (1, 2):
            ix = np.flatnonzero((stage == s) & (library == k))
            if len(ix) == 0:
                raise ValueError(f"Empty stage and library pair {s}, {k}")
            pools.append(ix)
    if sum(map(len, pools)) != len(z):
        raise ValueError("Cells outside expected stage/library pattern")
    return pools


def fixed_phase_bootstrap(z, pools, seed, replicates):
    """Resample within library without changing fitted cell phases."""
    rng = np.random.default_rng(seed)
    draw = np.zeros((replicates, len(STAGES)), complex)
    for j, ix in enumerate(pools):
        draw[:, j // 2] += z[rng.choice(ix, size=(replicates, len(ix)), replace=True)].sum(1)
    return directions(draw)


def stage_readout(truth, method, values, scale, seed, replicates=1000):
    stage, lib = truth["stage"], truth["library"]
    linear = method in ("pc1", "dpt")
    if linear:
        if scale != "rank":
            raise ValueError("No native angle for linear methods")
        percentile = (rankdata(values) - 1) / len(values)
        angle = TAU * percentile
    else:
        angle = rank_phase(values) if scale == "rank" else np.asarray(values)
    z = np.exp(1j * angle)
    pools = combined(z, stage, lib)
    strata = np.array([z[ix].mean() for ix in pools]).reshape((-1, 2))
    counts = np.array(list(map(len, pools))).reshape((-1, 2))
    means = (strata * counts).sum(1) / counts.sum(1)
    theta = directions(means)
    signs = triplet_signs(theta)
    sign = 1 if signs.sum() >= 0 else -1
    btheta = fixed_phase_bootstrap(z, pools, seed, replicates)
    bscore = triplet_score(btheta)
    lo, hi = np.quantile(bscore, [0.025, 0.975])
    scores = {
        "triplets": triplet_score(theta),
        "series_1": triplet_score(directions(strata[:, 0])),
        "series_2": triplet_score(directions(strata[:, 1])),
        "ties": int((signs == 0).sum()),
        "bootstrap_p025": lo,
        "bootstrap_p975": hi,
    }
    if linear:
        medians = np.array([np.median(percentile[stage == i]) for i in range(len(STAGES))])
        scores.update(linear_cast=abs(medians[4] - medians[0]), linear_regen=abs(medians[-1] - medians[0]))
        scores["linear_contrast"] = scores["linear_cast"] - scores["linear_regen"]
    else:
        boot_contrast = np.abs(wrap(btheta[:, 4] - btheta[:, 0])) - np.abs(wrap(btheta[:, -1] - btheta[:, 0]))
        scores.update(
            circular_variance=1 - np.abs(means).mean(),
            minimum_resultant=np.abs(means).min(),
            cast=abs(wrap(theta[4] - theta[0])),
            regen=abs(wrap(theta[-1] - theta[0])),
            return_p025=np.quantile(boot_contrast, 0.025),
            return_p975=np.quantile(boot_contrast, 0.975),
            return_positive=np.mean(boot_contrast > 0),
        )
        scores["contrast"] = scores["cast"] - scores["regen"]
    stages = []
    for i, t in enumerate(STAGES):
        row = {"stage": t, "index": i, "n1": counts[i, 0], "n2": counts[i, 1]}
        if linear:
            row["linear_median"] = medians[i]
        else:
            row.update(
                direction=theta[i],
                aligned=wrap(sign * (theta[i] - theta[0])),
                resultant=abs(means[i]),
                series_1=directions(strata[i, 0]),
                series_2=directions(strata[i, 1]),
                r1=abs(strata[i, 0]),
                r2=abs(strata[i, 1]),
                bootstrap_resultant=abs(np.mean(np.exp(1j * btheta[:, i]))),
                bootstrap_error_p95=np.quantile(np.abs(wrap(btheta[:, i] - theta[i])), 0.95),
            )
        stages.append(row)
    return scores, stages, theta


def overlap_agreement(fits, linear=False):
    """Compare refits solely on cells appearing in both samples."""
    rows = []
    for (a, (id_a, x)), (b, (id_b, y)) in combinations(fits.items(), 2):
        shared, i, j = np.intersect1d(id_a, id_b, return_indices=True)
        if len(shared) < 3:
            raise ValueError("Insufficient overlap")
        if linear:
            val = abs(spearmanr(x[i], y[j]).statistic)
        else:
            val = circular_agreement(x[i], y[j])
        rows.append({"first": a, "second": b, "overlap": len(i), "agreement": val})
    return rows
