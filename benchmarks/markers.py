"""Held-out expression and RNA peak separation for the fibroblast panel."""

import numpy as np

from .fitters import expression
from .phase_metrics import harmonic_gain, rank_phase
from .statistics import harmonic_fit, wrap


def anchor_direction(angle, counts, depth, covariates, n_s=4):
    """Use only reserved spliced anchors to choose the direction of progression."""
    t = expression(counts, depth)
    z = (t - t.mean(0)) / t.std(0)
    if not np.isfinite(z).all():
        raise ValueError("Degenerate anchor")
    peaks, amps = harmonic_fit(angle, z, covariates)
    # Averaging the fitted coefficients is equivalent to fitting mean z-scores.
    vectors = amps * np.exp(1j * peaks)
    s, m = vectors[:n_s], vectors[n_s:]
    a, b = s.mean(), m.mean()
    delta = wrap(np.angle(b) - np.angle(a))
    ambiguous = min(abs(a), abs(b), abs(np.sin(delta))) < 1e-12
    sign = int(np.sign(delta)) if not ambiguous else 0
    same = 0
    for i in range(len(vectors)):
        x = np.delete(s, i).mean() if i < n_s else a
        y = b if i < n_s else np.delete(m, i - n_s).mean()
        same += int(np.sign(wrap(np.angle(y) - np.angle(x))) == sign)
    return {
        "direction": sign,
        "anchor_s": np.angle(a),
        "anchor_g2m": np.angle(b),
        "amplitude_s": abs(a),
        "amplitude_g2m": abs(b),
        "separation": abs(delta),
        "leave_one_agreement": same / len(vectors),
    }


def barcode_prefixes(ids):
    return np.array([tag.split(":", 1)[0] for tag in ids])


def marker_errors(names, depth, truth, method, raw):
    """Disclose the two held-out error sums behind each rank and depth spliced gain."""
    y = expression(truth["validation_s"], depth)
    cells = truth["folds"]
    if y.shape != (len(cells), len(names)) or len(np.unique(cells)) != 5:
        raise ValueError("Inconsistent validation folds")
    phi = rank_phase(raw)
    base = np.column_stack((np.ones(len(depth)), np.log(depth)))
    full = np.column_stack((base, np.sin(phi), np.cos(phi)))
    rows = []
    for fold in np.unique(cells):
        test = cells == fold
        errors = []
        # Refit all target regressions at once on the training cells only.
        for x in (base, full):
            beta, _, rank, _ = np.linalg.lstsq(x[~test], y[~test], rcond=None)
            if rank != x.shape[1]:
                raise ValueError("Unidentified prediction model")
            prediction = np.einsum("ij,jk->ik", x[test], beta)
            errors.append(np.sum((y[test] - prediction) ** 2, axis=0))
        for gene, baseline, ordered in zip(names, *errors, strict=True):
            rows.append(
                {
                    "method": method,
                    "gene": gene,
                    "cell_fold": fold,
                    "test_cells": test.sum(),
                    "depth_sse": baseline,
                    "depth_phase_sse": ordered,
                }
            )
    return rows


def marker_readout(config, key, data, truth, method, raw):
    names = config["panels"][key]["validation"]
    anchor_table, markers = [], []
    if set(names).union(config["anchors"]) & set(truth["genes"]):
        raise ValueError("Marker leakage")
    ys = expression(truth["validation_s"], data["depth"])
    yu = expression(truth["validation_u"], data["udepth"])
    if ys.shape != yu.shape or ys.shape != (len(raw), len(names)):
        raise ValueError("Inconsistent held-out RNA arrays")
    # An additional adjustment for the two observed sequencing prefixes.
    prefixes = barcode_prefixes(truth["ids"])
    levels = np.unique(prefixes)
    codes = (prefixes[:, None] == levels[None, 1:]).astype(float)
    for scale, angle in (("rank", rank_phase(raw)), ("native", raw)):
        for adjust in ("depth", "depth_prefix"):
            design = [np.log(data[k])[:, None] for k in ("depth", "udepth")]
            if adjust == "depth_prefix":
                design = [np.column_stack((x, codes)) for x in design]
            x_s, x_u = design
            anchor = anchor_direction(angle, truth["orientation"], data["depth"], x_s)
            shared = {"task": key, "method": method, "scale": scale, "adjustment": adjust, "cells": len(angle)}
            anchor_table.append({**shared, **anchor})
            ps, amps = harmonic_fit(angle, ys, x_s)
            pu, ampu = harmonic_fit(angle, yu, x_u)
            for j, name in enumerate(names):
                gain = harmonic_gain(angle, ys[:, j], truth["folds"], covariates=x_s)
                gain_u = harmonic_gain(angle, yu[:, j], truth["folds"], covariates=x_u)
                delta = wrap(ps[j] - pu[j])
                directed = anchor["direction"] != 0 and min(amps[j], ampu[j]) > 1e-12
                markers.append(
                    {
                        **shared,
                        "gene": name,
                        "class": config["markers"][name],
                        "gain_s": gain,
                        "gain_u": gain_u,
                        "amplitude_s": amps[j],
                        "amplitude_u": ampu[j],
                        "peak_s": ps[j],
                        "peak_u": pu[j],
                        "abs_offset": abs(delta),
                        "offset": anchor["direction"] * delta if directed else np.nan,
                    }
                )
    return anchor_table, markers


def paired_adapter_check(paired, single, proxy):
    """No U layer is passed to single. Require identical native and adapted fits."""
    from .phase_metrics import circular_agreement

    errors = {}
    for name in ("initial", "losses", "phase", "harmonics", "harmonics_sd"):
        a, b = paired[name], single[name]
        if a.shape != b.shape:
            raise ValueError(f"Incompatible {name}")
        errors[f"max_error_{name}"] = float(np.max(np.abs(a - b)))
    errors["exact"] = all(v == 0 for v in errors.values())
    errors["rank_agreement"] = circular_agreement(paired["phase"], single["phase"])
    errors["proxy_rank_agreement"] = circular_agreement(paired["phase"], proxy["phase"])
    errors["proxy_angle_agreement"] = circular_agreement(paired["phase"], proxy["phase"], ranks=False)
    return errors
