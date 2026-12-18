"""Export the interactive point clouds from the same public arrays as the figures."""

import base64
import json
from contextlib import ExitStack

import numpy as np
import pandas as pd

from ..coverage import require
from .additional import DIAG
from .biology import OUT as BIO
from .core import SAMPLES, WINDOWS
from .figures import FIG, results
from .screen import GROUPS, OUTPUT, design


# Compact drawing coordinates only. Scores use the full precision stored in screen/.
def pack(x, lim):
    scaled = np.rint(32760 * np.asarray(x, dtype=float) / lim)
    require(np.abs(scaled).max(initial=0) <= 32760, "Display scale")
    buf = scaled.astype("<i2")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def make():
    d = design()
    t, summary = results()
    draws = t.set_index(["window", "recipe", "seed", "panel"])
    med = summary.set_index(["window", "recipe", "panel"])
    other = pd.read_csv(DIAG / "first-draw-raw.csv").set_index(["window", "recipe", "seed", "panel"])
    data = {"names": d["terms"].tolist(), "sets": {}, "stage": {}}
    with ExitStack() as stack:

        def read(path):
            return stack.enter_context(np.load(path))

        traces = [read(BIO / (file + ".npz")) for file in ("main", "other", "paired-markers")]
        before = read(DIAG / "first-draw-raw.npz")
        for w in WINDOWS:
            data["stage"][w] = d["stage"][d[w]].tolist()
            sets = [{} for _ in range(50)]
            for g in ("main", "other"):
                geo = read(OUTPUT / f"{g}-{w}-geometry.npz")
                diagrams = read(OUTPUT / f"{g}-{w}-diagrams.npz")
                for field in geo.files:
                    if not field.endswith("_pc"):
                        continue
                    prefix = field[:-3]
                    recipe, s, j = prefix.rsplit("_", 2)
                    idx, seed = int(j), int(s)
                    z = med.loc[w, recipe, idx]
                    row = draws.loc[w, recipe, seed, idx]
                    panel = sets[idx].setdefault(
                        recipe,
                        {
                            "n": int(row.genes),
                            "med": round(z.score, 6),
                            "rank": float(z["rank"]),
                            "top": int(z.top_five),
                            "clouds": [],
                        },
                    )
                    require(recipe in GROUPS[g] and len(panel["clouds"]) == SAMPLES.index(seed), "Draw order")
                    a, b = geo[field][:, :3], geo[prefix + "_x"][:, :3]
                    if a.shape[1] == 2:
                        a, b = np.c_[a, np.zeros(len(a))], np.c_[b, np.zeros(len(b))]
                    lim = max(np.abs(a).max(), np.abs(b).max())
                    h = diagrams[prefix + "_h"]
                    if recipe == "primary":
                        h0 = diagrams[prefix + "_raw_h"]
                        raw = draws.loc[w, "unsmoothed", seed, idx]
                    else:
                        h0 = before[w + "_" + prefix + "_raw_h"]
                        raw = other.loc[w, recipe, seed, idx]
                    dist = max(h.max(initial=0), h0.max(initial=0), 1e-6)
                    trace = next((f[prefix + "_trace"].tolist() for f in traces if prefix + "_trace" in f), [])
                    kept = diagrams[prefix + "_ids"] if recipe == "post02" else np.arange(len(a))
                    dropped = np.setdiff1d(np.arange(len(a)), kept)
                    require(len(kept) == len(b) and len(a) == 1100 and (not trace or max(trace) < len(b)), "Row index")
                    panel["clouds"].append(
                        {
                            "lim": float(lim),
                            "dist": float(dist),
                            "base": pack(a, lim),
                            "smooth": pack(b, lim),
                            "h0": pack(h0, dist),
                            "h": pack(h, dist),
                            "trace": trace,
                            "drop": dropped.tolist(),
                            "raw": round(float(raw.ring), 6),
                            "score": round(row.ring, 6),
                            "place": float(row.sample_rank),
                        }
                    )
            require(all(len(p["primary"]["clouds"]) == 10 for p in sets), "Incomplete interactive figure")
            data["sets"][w] = sets
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
    path = FIG / "cloud-data.js"
    path.write_text("const prostateStudy = " + payload + ";\n")
    print(path.name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    make()
