"""Single lookup for numerical statements shared by the report and manuscript insert."""

import pandas as pd

from .storage import OUT

CORE = ("chunter", "pca", "velocycle", "scprisma")
DISPLAY = dict(zip(CORE + ("pc1", "dpt"), ("cHunter", "PCA", "VeloCycle", "scPrisma", "PC1", "Diffusion")))


def probability(x):
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def interval(row, digits=3):
    return f"{row['mean']:.{digits}f} [{row.lower:.{digits}f}, {row.upper:.{digits}f}]"


def percent(v):
    return f"{100 * v:.1f}%"


class Evidence:
    def __init__(self, root=OUT):
        self.root = root
        self.tables = {p.stem: pd.read_csv(p) for p in root.glob("*.csv")}
        self.tables.update({"luminal_" + p.stem: pd.read_csv(p) for p in (root / "luminal").glob("*.csv")})

    def select(self, name, **fields):
        table = self.tables[name]
        for key, v in fields.items():
            table = table.loc[table[key] == v]
        return table

    def one(self, name, **fields):
        result = self.select(name, **fields)
        if len(result) != 1:
            raise ValueError(f"Expected one row of {name} for {fields}. Found {len(result)}")
        return result.iloc[0]

    def sim(self, name, group="mixed", metric="agreement"):
        return self.one("simulation_summary", panel=group, method=name, metric=metric)

    def change(self, name, metric="agreement"):
        return self.one("mixture_change", method=name, first="mixed", minus="circle", metric=metric)

    def joint(self, second, gradient="arc_gain"):
        row = self.one("mixture_joint", panel="mixed", first="chunter", second=second, gradient=gradient)
        counts = row[["first_both", "second_both", "first_phase_only", "first_gradient_only", "ties"]]
        if row.n != 20 or counts.sum() != row.n:
            raise ValueError("Incomplete joint comparison")
        return row

    def compare(self, a, b, metric="agreement", panel="mixed"):
        return self.one("simulation_contrasts", first=a, minus=b, metric=metric, panel=panel)

    def markers(self, name, panel="cap", scale="rank", adjustment="depth"):
        return self.one("marker_summary", panel=panel, method=name, scale=scale, adjustment=adjustment)

    def prostate(self, name, panel="prostate", scale="rank"):
        return self.one("prostate_summary", panel=panel, method=name, scale=scale)

    def stage(self, name, panel="prostate", scale="rank"):
        return self.one("stage_tests", panel=panel, method=name, scale=scale)

    def fit(self, name, panel):
        return self.one("fit_summary", panel=panel, method=name)

    def solver_errors(self, method):
        runs = self.select("fits", method=method)
        large = runs[runs.panel.isin(["circle", "mixed"])]
        if len(large) != 40 or not (large.status == "ok").all():
            raise ValueError("Incomplete large-panel solver diagnostics")
        return int(large.large_error.sum())

    def primary(self):
        return [
            [
                DISPLAY[m] if m in CORE else "scPrisma*",
                f"{self.sim(m, 'circle')['mean']:.3f}",
                f"{self.sim(m)['mean']:.3f}",
                percent(self.markers(m)["median"]),
                percent(self.stage(m).agreement),
                probability(self.stage(m).holm_4) if m in CORE else "—",
            ]
            for m in (*CORE, "scprisma_alpha")
        ]

    def validation(self):
        return [
            [
                DISPLAY.get(m, "scPrisma*"),
                percent(self.markers(m)["median"]),
                percent(self.markers(m, "cap_large")["median"]),
                f"{int(self.markers(m).offset_positive)}/{int(self.markers(m).offset_n)}",
                f"{self.markers(m).offset_median:.2f}",
                f"{self.markers(m).abs_offset_median:.2f}",
            ]
            for m in (*CORE, "scprisma_alpha")
        ]

    def chronology(self):
        return [
            [
                DISPLAY.get(m, "scPrisma*"),
                percent(self.stage(m).agreement),
                percent(self.prostate(m).series_1_mean),
                percent(self.prostate(m).series_2_mean),
                probability(self.stage(m).holm_4) if m in CORE else "—",
                f"{self.prostate(m).contrast:+.2f}",
                f"{self.prostate(m).median_overlap_rank_agreement:.2f}",
            ]
            for m in (*CORE, "scprisma_alpha")
        ]

    def summary(self):
        return {
            "fits": len(self.tables["fits"]),
            "completed": int((self.tables["fits"].status == "ok").sum()),
            "positive": int((self.tables["stage_tests"].holm_4 <= 0.05).sum()),
            "min_stack": self.tables["dependency_check"].rank_agreement.min(),
            "min_proxy": self.tables["adapter"].proxy_rank_agreement.min(),
            "max_proxy": self.tables["adapter"].proxy_rank_agreement.max(),
            "all_agree": bool(self.tables["adapter"].exact.all()),
            "small_cells": int(self.select("inputs", panel="cap").cells.min()),
            "big_cells": int(self.select("inputs", panel="cap_large").cells.max()),
            "mouse_min": int(self.select("inputs", panel="prostate").cells.min()),
            "mouse_max": int(self.select("inputs", panel="prostate").cells.max()),
            "min_genes": int(self.select("inputs", panel="prostate").genes.min()),
            "max_genes": int(self.select("inputs", panel="prostate").genes.max()),
        }

    def pooled(self, method, panel="prostate"):
        return self.one("luminal_summary", panel=panel, method=method)

    def backend(self):
        path = self.root / "backend/comparison.csv"
        if not path.exists():
            return None
        frame = pd.read_csv(path)
        geometric = frame[frame.method == "chunter"]
        if len(frame) != 460 or len(geometric) != 230 or frame.duplicated(["cohort", "task", "method"]).any():
            raise ValueError("Incomplete numerical replay")
        return {
            "n": len(geometric),
            "identical": int(geometric.h1_identical.sum()),
            "maximum": float(geometric.max_error_rad.max()),
            "minimum": float(geometric.rank_agreement.min()),
            "warnings": int(geometric.matmul_original.sum()),
            "alternative": int(geometric.matmul_openblas.sum()),
        }

    def composition(self):
        rows = []
        for m in CORE:
            row = self.pooled(m)
            rows.append(
                [
                    DISPLAY[m],
                    percent(row.l1),
                    percent(row.pooled),
                    f"{100 * row.delta:+.2f}",
                    f"{100 * row.delta_abs_mean:.2f}",
                    f"{100 * row.shared_delta:+.2f}",
                    f"{row.return_delta:+.2f}",
                    f"{row.shared_rank_agreement_median:.3f}",
                ]
            )
        return rows

    def exchanges(self):
        data = self.tables["luminal_libraries"]
        counts = data.groupby("draw").exchanged.sum()
        pool = data.drop_duplicates("batch")
        people = int(pool[["available_l1", "available_l2", "available_l3"]].sum().sum())
        changed = (self.tables["luminal_inputs"][["added", "removed"]].notna().any(axis=1)).sum()
        return {
            "people": people,
            "low": int(counts.min()),
            "high": int(counts.max()),
            "mean": float(counts.mean()),
            "proportion": float(counts.sum() / 22000),
            "changed": int(changed),
            "fits": len(self.tables["luminal_fits"]),
            "completed": int((self.tables["luminal_fits"].status == "ok").sum()),
        }
