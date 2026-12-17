"""Predefined contrasts across independent draws and descriptive stability for biological data."""

from itertools import combinations

import numpy as np
import pandas as pd

from .run import CORE
from .sensitivity import PINNED
from .statistics import bootstrap_means

SIM_METRICS = (
    "agreement",
    "native",
    "arc_gain",
    "arc_native",
    "arc_dcor",
    "accidental_agreement",
    "gene_agreement",
    "gene_aligned",
    "gene_native",
)
TIE = 1e-12


def directions(values):
    """Do not interpret floating-point noise near zero as a win or loss."""
    x = np.asarray(values)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite paired contrast")
    tol = TIE
    return {
        "positive": int((x > tol).sum()),
        "negative": int((x < -tol).sum()),
        "numerical_ties": int((np.abs(x) <= tol).sum()),
    }


def distribution(x):
    x = np.asarray(x, dtype=float)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Nonfinite or empty group")
    return {
        "n": len(x),
        "mean": x.mean(),
        "median": np.median(x),
        "q25": np.quantile(x, 0.25),
        "q75": np.quantile(x, 0.75),
        "min": x.min(),
        "max": x.max(),
    }


def mixture_joint(table):
    """Compare phase recovery and gradient association on the same draws."""
    rows = []
    measures = (("agreement", "arc_gain"), ("native", "arc_native"), ("agreement", "arc_dcor"))
    for panel, data in table[table.panel.isin(["mixed", "mixed_small"])].groupby("panel"):
        for phase, gradient in measures:
            if phase not in data or gradient not in data:
                continue
            wide = data.pivot(index="draw", columns="method", values=[phase, gradient])
            for a, b in combinations((*CORE, "scprisma_alpha"), 2):
                if a not in wide[phase] or b not in wide[phase]:
                    continue
                d = wide.loc[:, [(phase, a), (phase, b), (gradient, a), (gradient, b)]].dropna()
                if d.empty:
                    continue
                if not np.isfinite(d.to_numpy()).all():
                    raise ValueError("Nonfinite joint contrast")
                p = d[phase, a] - d[phase, b]
                g = d[gradient, a] - d[gradient, b]
                rows.append(
                    {
                        "panel": panel,
                        "phase": phase,
                        "gradient": gradient,
                        "first": a,
                        "second": b,
                        "n": len(d),
                        "first_both": ((p > TIE) & (g < -TIE)).sum(),
                        "second_both": ((p < -TIE) & (g > TIE)).sum(),
                        "first_phase_only": ((p > TIE) & (g > TIE)).sum(),
                        "first_gradient_only": ((p < -TIE) & (g < -TIE)).sum(),
                        "ties": ((abs(p) <= TIE) | (abs(g) <= TIE)).sum(),
                    }
                )
    return pd.DataFrame(rows)


def simulation_tables(table):
    table = table[table.method != PINNED]
    means, contrasts = [], []
    for (panel, method), frame in table.groupby(["panel", "method"]):
        for m in SIM_METRICS:
            if m not in frame or frame[m].isna().all():
                continue
            vals = frame.sort_values("draw")[m].values
            if len(vals) > 1:
                means.append(
                    {
                        "panel": panel,
                        "method": method,
                        "metric": m,
                        **bootstrap_means(vals),
                        "median": np.median(vals),
                        "min": min(vals),
                        "max": max(vals),
                    }
                )
    for panel, frame in table.groupby("panel"):
        for m in SIM_METRICS:
            if m not in frame or frame[m].isna().all():
                continue
            wide = frame.pivot(index="draw", columns="method", values=m)
            pairs = [
                *combinations(CORE, 2),
                ("velocycle", "velocycle200"),
                ("scprisma300", "scprisma"),
                ("scprisma_alpha", "scprisma"),
                ("chunter", "scprisma_alpha"),
                ("scprisma300", "scprisma_alpha"),
                ("scprisma_numpy", "scprisma"),
                ("chunter", "chunter2"),
                ("chunter_su", "chunter"),
                ("chunter_su", "chunter2_su"),
                ("chunter_su", "pca_su"),
                ("chunter2_su", "pca_su"),
                ("pca_su", "pca"),
            ]
            for a, b in pairs:
                if a not in wide or b not in wide:
                    continue
                vals = (wide[a] - wide[b]).dropna().values
                if len(vals) >= 2:
                    contrasts.append(
                        {
                            "panel": panel,
                            "metric": m,
                            "first": a,
                            "minus": b,
                            **bootstrap_means(vals),
                            **directions(vals),
                        }
                    )
    changes = []
    for pure, mixed in (("circle", "mixed"), ("circle_small", "mixed_small")):
        x = table[table.panel.isin([pure, mixed])]
        for m in ("agreement", "native", "arc_gain", "arc_dcor"):
            if m not in x:
                continue
            for method, frame in x.groupby("method"):
                wide = frame.pivot(index="draw", columns="panel", values=m)
                if pure not in wide or mixed not in wide:
                    continue
                vals = (wide[mixed] - wide[pure]).dropna().values
                if len(vals) > 1:
                    changes.append(
                        {
                            "first": mixed,
                            "minus": pure,
                            "method": method,
                            "metric": m,
                            **bootstrap_means(vals),
                            **directions(vals),
                        }
                    )
    return {
        "simulation_summary": pd.DataFrame(means),
        "simulation_contrasts": pd.DataFrame(contrasts),
        "mixture_change": pd.DataFrame(changes),
        "mixture_joint": mixture_joint(table),
    }


def marker_tables(frame, anchors):
    keys = ["panel", "method", "scale", "adjustment"]
    frame = frame[frame.method != PINNED]
    summaries = []
    for group, block in frame.groupby(keys):
        require_unique = block["gene"].nunique()
        if require_unique != len(block):
            raise ValueError("Duplicate held-out marker")
        a = anchors
        for name, tag in zip(keys, group):
            a = a[a[name] == tag]
        desc = distribution(block.gain_s)
        valid = block.offset.dropna()
        summaries.append(
            {
                **dict(zip(keys, group)),
                **desc,
                "positive_gains": int((block.gain_s > 0).sum()),
                "gain_u_median": block.gain_u.median(),
                "offset_n": len(valid),
                "offset_positive": int((valid > 0).sum()),
                "offset_median": valid.median(),
                "abs_offset_median": block.abs_offset.median(),
                "offset_resultant": abs(np.exp(1j * valid.to_numpy()).mean()) if len(valid) else np.nan,
                "min_anchor_agreement": a.leave_one_agreement.min(),
                "min_separation": a.separation.min(),
                "max_separation": a.separation.max(),
            }
        )
    differences = []
    for (panel, scale, adjust), block in frame.groupby(["panel", "scale", "adjustment"]):
        wide = block.pivot(index="gene", columns="method", values="gain_s")
        for a, b in [*combinations(CORE, 2), ("chunter", "scprisma_alpha"), ("scprisma_alpha", "scprisma")]:
            if a not in wide or b not in wide:
                continue
            delta = (wide[a] - wide[b]).dropna().to_numpy()
            if len(delta):
                differences.append(
                    {
                        "panel": panel,
                        "scale": scale,
                        "adjustment": adjust,
                        "first": a,
                        "minus": b,
                        **distribution(delta),
                        **directions(delta),
                    }
                )
    return {"marker_summary": pd.DataFrame(summaries), "marker_contrasts": pd.DataFrame(differences)}


def prostate_contrasts(frame):
    """Compare methods on the same cells without treating refits as biological replicates."""
    pairs = [
        *combinations(CORE, 2),
        ("chunter", "scprisma_alpha"),
        ("scprisma_alpha", "scprisma"),
        ("chunter", "pc1"),
        ("chunter", "dpt"),
    ]
    rows = []
    for (panel, scale), part in frame.groupby(["panel", "scale"]):
        for field in ("triplets", "contrast"):
            wide = part.pivot(index="draw", columns="method", values=field)
            for a, b in pairs:
                if a not in wide or b not in wide:
                    continue
                diffs = (wide[a] - wide[b]).dropna().to_numpy()
                if len(diffs):
                    rows.append(
                        {
                            "panel": panel,
                            "scale": scale,
                            "metric": field,
                            "first": a,
                            "minus": b,
                            **distribution(diffs),
                            **directions(diffs),
                        }
                    )
    return pd.DataFrame(rows)


def prostate_tables(frame, overlaps, stages):
    summaries = []
    for (panel, method, scale), block in frame[frame.method != PINNED].groupby(["panel", "method", "scale"]):
        over = overlaps[(overlaps.panel == panel) & (overlaps.method == method)]
        result = {
            "panel": panel,
            "method": method,
            "scale": scale,
            **distribution(block.triplets),
            "series_1_mean": block.series_1.mean(),
            "series_2_mean": block.series_2.mean(),
            "median_bootstrap_lower": block.bootstrap_p025.median(),
            "median_bootstrap_upper": block.bootstrap_p975.median(),
            "median_overlap": over.overlap.median(),
            "median_overlap_rank_agreement": over.agreement.median(),
        }
        for col in (
            "circular_variance",
            "minimum_resultant",
            "cast",
            "regen",
            "contrast",
            "return_positive",
            "linear_cast",
            "linear_regen",
            "linear_contrast",
        ):
            if col in block and block[col].notna().any():
                result["mean_minimum_resultant" if col == "minimum_resultant" else col] = block[col].mean()
                if col in ("contrast", "linear_contrast"):
                    result["draws_positive"] = int((block[col] > 0).sum())
                    result["contrast_median"] = block[col].median()
                    result["contrast_min"] = block[col].min()
                    result["contrast_max"] = block[col].max()
        summaries.append(result)
    s = stages[(stages.method != PINNED) & stages.resultant.notna()]
    by_stage = []
    for (panel, method, scale, index, label), block in s.groupby(["panel", "method", "scale", "index", "stage"]):
        by_stage.append(
            {
                "panel": panel,
                "method": method,
                "scale": scale,
                "index": index,
                "stage": label,
                **distribution(block.resultant),
                "draws_below_0.1": int((block.resultant < 0.1).sum()),
                "median_angular_error_p95": block.bootstrap_error_p95.median(),
            }
        )
    return {
        "prostate_summary": pd.DataFrame(summaries),
        "stage_strength": pd.DataFrame(by_stage),
        "prostate_contrasts": prostate_contrasts(frame),
    }


def fit_tables(table):
    rows = []
    for (group, method), frame in table.groupby(["panel", "method"]):
        good = frame[frame.status == "ok"]
        row = {
            "panel": group,
            "method": method,
            "attempted": len(frame),
            "ok": len(good),
            "min_cells": frame.cells.min(),
            "max_cells": frame.cells.max(),
            "min_genes": frame.genes.min(),
            "max_genes": frame.genes.max(),
            "median_seconds": good.seconds.median(),
            "max_worker_mib": frame.worker_high_water_mib.max(),
            "warnings": int((frame.warnings > 0).sum()),
            "matmul": int(frame.matmul.sum()),
        }
        for col in (
            "native_resultant",
            "largest_gap_rad",
            "tie_fraction",
            "close_fraction",
            "rounded_tie_fraction",
            "row_error",
            "column_error",
            "scaled_sd",
            "scaled_mass",
            "prior_agreement",
        ):
            if col in good and good[col].notna().any():
                row[col + "_median"] = good[col].median()
                row[col + "_max"] = good[col].max()
        if "scaled_sd" in good and good.scaled_sd.notna().any():
            row.update(near_uniform=int(good.near_uniform.sum()), large_error=int(good.large_error.sum()))
        if "native_resultant" in good and good.native_resultant.notna().any():
            row["high_concentration"] = int((good.native_resultant > 0.90).sum())
        if "steps" in good and good.steps.notna().any():
            row.update(
                loss_down=int((good.loss_last_tenth < good.loss_first_tenth).sum()),
                last_tenth_change=(
                    (good.loss_last_tenth - good.loss_previous_tenth) / good.loss_previous_tenth.abs()
                ).median(),
            )
        rows.append(row)
    return {"fit_summary": pd.DataFrame(rows)}


def summarize(tables):
    out = simulation_tables(tables["simulation"])
    out.update(marker_tables(tables["markers"], tables["anchors"]))
    out.update(prostate_tables(tables["prostate"], tables["overlap"], tables["stages"]))
    out.update(fit_tables(tables["fits"]))
    rows = []
    for panel, block in tables["ring_tests"].groupby("panel"):
        rows.append({"panel": panel, **distribution(block.score), "p_le_0.05": int((block.p <= 0.05).sum())})
    out["ring_summary"] = pd.DataFrame(rows)
    rows = []
    for method, block in tables["filter"].groupby("representation"):
        for metric in ("arc_gain", "cycle_gain"):
            rows.append({"representation": method, "metric": metric, **bootstrap_means(block[metric])})
    out["filter_summary"] = pd.DataFrame(rows)
    return out
