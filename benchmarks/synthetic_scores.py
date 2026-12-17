"""Score cell recovery, gradient leakage, switch peaks and the residual expression matrix."""

import itertools

import numpy as np

from .fitters import expression
from .phase_metrics import circular_agreement, harmonic_gain, rank_phase
from .run import CORE
from .statistics import distance_correlation, harmonic_fit, orientation, ridge_readout


def reference_peaks(truth, peaks):
    ids = truth["ids"].astype(int)
    rna = truth["noiseless"]
    peak_phases = []
    for left, right in itertools.pairwise(peaks):
        ix = np.flatnonzero((ids >= left) & (ids < right))
        if len(ix) != right - left:
            raise ValueError("Partially observed reference period")
        # Break ties at earliest time in the complete period, independent of input shuffling.
        ix = ix[np.argsort(ids[ix])]
        peak_phases.append(truth["phase"][ix[np.argmax(rna[ix], axis=0)]])
    z = np.exp(1j * np.asarray(peak_phases)).mean(0)
    if (np.abs(z) < 1e-12).any():
        raise ValueError("Ambiguous peak reference")
    return np.angle(z)


def scores(group, data, truth, raw, reference=None):
    """Do not score the arc or shuffled controls as having a target cycle."""
    rank = rank_phase(raw)
    true = truth["phase"]
    row = {}
    if group == "shuffle":
        row["accidental_agreement"] = circular_agreement(raw, true)
    elif group != "arc":
        row.update(agreement=circular_agreement(raw, true), native=circular_agreement(raw, true, ranks=False))
    if group in ("circle", "circle_small", "mixed", "mixed_small", "arc"):
        row.update(
            arc_gain=harmonic_gain(rank, truth["arc"], truth["folds"]),
            arc_native=harmonic_gain(raw, truth["arc"], truth["folds"]),
            arc_dcor=distance_correlation(rank, truth["arc"]),
        )
    genes = []
    if group == "switch":
        if reference is None:
            raise ValueError("Missing true switch peaks")
        peak, amp = harmonic_fit(rank, np.log1p(data["S"].astype(float)))
        sign = orientation(raw, true)
        aligned = rank_phase(sign * peak) - rank_phase(reference)
        row.update(
            gene_agreement=circular_agreement(peak, reference),
            gene_aligned=abs(np.exp(1j * aligned).mean()),
            gene_native=circular_agreement(peak, reference, ranks=False),
        )
        genes = [
            {"gene": g, "reference": p, "fitted": q, "amplitude": a, "cell_direction": sign}
            for g, p, q, a in zip(truth["genes"], reference, peak, amp)
        ]
    return row, genes


def residuals(x, phase):
    theta = rank_phase(phase)
    design = np.column_stack((np.ones(len(theta)), np.sin(theta), np.cos(theta)))
    coef, _, rank, _ = np.linalg.lstsq(design, x, rcond=None)
    if rank != 3:
        raise ValueError("Rank deficient harmonic model for residuals")
    return x - np.einsum("ij,jk->ik", design, coef)


def filter_readout(data, truth, fits):
    x = expression(data["S"], data["depth"])
    methods = {"unfiltered": x}
    if "scprisma_filter" in fits:
        methods["scprisma_filter"] = fits["scprisma_filter"]["filtered"]
    for method in CORE:
        if method in fits:
            methods[method + "_residual"] = residuals(x, fits[method]["phase"])
    true_phase = truth["phase"].astype(float)
    y = [truth["arc"].astype(float), np.column_stack((np.cos(true_phase), np.sin(true_phase)))]
    rows = []
    for name, z in methods.items():
        if x.shape != z.shape or not np.isfinite(z).all():
            raise ValueError("Invalid filtered matrix")
        arc, cycle = ridge_readout(z, y, truth["folds"])
        rows.append({"representation": name, "arc_gain": arc, "cycle_gain": cycle})
    return rows
