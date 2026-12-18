"""Read empirical tables, cell-level results and raw H1 diagrams from the local ZIP with NumPy only."""

import csv
import hashlib
import io
import json
from zipfile import ZipFile

import numpy as np


class Pilot:
    """Context manager for the synthetic archive. All cell arrays follow input row order."""

    def __init__(self, path="pilot150-reanalysis.zip"):
        self.files = ZipFile(path)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.files.close()

    def verify(self):
        expected = json.loads(self.files.read("manifest.json"))
        if set(self.files.namelist()) != set(expected) | {"manifest.json"}:
            raise ValueError("Unexpected file list")
        for k, digest in expected.items():
            if hashlib.sha256(self.files.read(k)).hexdigest() != digest:
                raise ValueError(k)
        return len(expected)

    def _npz(self, path):
        with np.load(io.BytesIO(self.files.read(path)), allow_pickle=False) as data:
            return dict(data)

    def table(self, name="ring_summary"):
        return list(csv.DictReader(io.StringIO(self.files.read(f"tables/{name}.csv").decode())))

    def small(self, seed=22001, panel="mixed", method="gene_robustnb_normal_60_6"):
        """Every 600-cell confirmation. Angles are present only on the two true cycles."""
        key = f"{panel}_{seed}_{method}.npz"
        trial = self._npz("pilot150/confirmation/" + key)
        src = self._npz(f"pilot150/fresh/{seed}.npz")
        scores = trial["scores"]
        out = {
            **trial,
            "counts": src[panel],
            "genes": src[panel + "_genes"],
            "ids": src["ids"],
            "p": float((1 + np.sum(scores[1:] >= scores[0])) / len(scores)),
        }
        if panel in ("mixed", "cycle"):
            a = self._npz("pilot150/confirmation_phases/" + key)
            out.update({k: v for k, v in a.items() if k != "source"})
            out.update(true=src["true"])
        if panel in ("mixed", "arc", "gradient_noise"):
            out.update(gradient=src["gradient"], folds=src["folds"])
        return out

    @staticmethod
    def diagram(trial, shuffle=0):
        """Zero is observed. Values 1 to 99 select independent gene shuffles."""
        if not 0 <= shuffle < len(trial["scores"]):
            raise IndexError(shuffle)
        a, b = trial["offsets"][shuffle : shuffle + 2]
        return trial["h1"][a:b]

    def large(self, seed=21102, panel="mixed", method="gene_robustnb_normal_150_3"):
        """3,000-cell evaluation. The H1 array is the observed diagram for a cHunter fit."""
        if not 21101 <= seed <= 21120:
            raise ValueError("Choose a 3,000-cell evaluation draw from 21101 through 21120")
        fit = self._npz(f"pilot150/fits/{panel}_{seed}_0/{method}.npz")
        src = self._npz(f"pilot150/independent/{seed}.npz")
        labels = self._npz(f"pilot150/labels/{seed}.npz")
        if panel == "mixed":
            counts = np.column_stack((src["cycle"], src["arc"]))[:, labels["order"]]
            genes = np.r_[src["genes"], src["arc_genes"]][labels["order"]]
        elif panel == "arc":
            counts, genes = src["arc"], src["arc_genes"]
        elif panel in ("cycle", "shuffle"):
            counts, genes = src["cycle"], src["genes"]
            if panel == "shuffle":
                counts = np.random.default_rng([81236, seed, 0]).permuted(counts, axis=0)
        else:
            raise ValueError(panel)
        out = {**fit, "counts": counts, "genes": genes, "ids": src["rows"]}
        if panel in ("cycle", "mixed"):
            out["true"] = src["true"]
        if panel in ("arc", "mixed"):
            out.update(gradient=labels["arc"], folds=labels["folds"])
        return out

    def permutations(self, seed=21102, panel="mixed"):
        """All 3,000-cell shuffled and unshuffled diffusion diagrams with score and stream."""
        return self._npz(f"pilot150/replication/{panel}_{seed}.npz")
