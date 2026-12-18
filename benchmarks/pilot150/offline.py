"""Build a portable offline viewer. Quantization affects display only, never fitting or scoring."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex

from ..embedding import alignment
from ..embedding_views import PALETTE
from ..phase_metrics import TAU, circular_agreement
from ..storage import HERE, INPUTS
from . import confirmation, fresh, ring, tables
from .data import BASE, DEVELOP, gradient, truth
from .examples import select
from .gallery import read
from .jobs import DIFFUSION, FIRST3, MEAN, PLANE, PRIMARY, STRONG
from .records import verify_scores

OUTPUT = HERE / "output" / "preprocessing-150.html"
NAMES = {
    "shuffle": "Shuffled expression",
    "arc": "Open gradient",
    "cycle": "Genuine cycle",
    "mixed": "Cycle + gradient",
    "gradient_noise": "Gradient + shuffled genes",
}
PANELS = ("cycle", "mixed", "shuffle", "arc")
LARGE = {
    "base": "Original PCA",
    PRIMARY: "Adjusted + local PCA",
    DIFFUSION: "Adjusted + diffusion",
    "gene_robustnb": "Adjusted PCA",
    STRONG: "Adjusted + stronger local PCA",
    MEAN: "Adjusted + local mean",
    FIRST3: "Adjusted + 3 diffusion modes",
    PLANE: "Adjusted + local plane",
    "normal_55_1": "One local pass on original PCA",
}
SMALL = {"base": "Original PCA", confirmation.STRONG: "Adjusted + local PCA"}


def encode(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def fraction(a):
    if np.min(a) < -1e-7 or np.max(a) > 1 + 1e-7:
        raise ValueError("Colour outside its range")
    return encode(np.rint(65535 * np.clip(a, 0, 1)).astype("<u2"))


def cloud(x, h):
    y = x[:, :3] - x[:, :3].mean(0)
    radius = float(np.max(np.linalg.norm(y, axis=1)))
    scale = float(h.max()) if len(h) else 1.0
    record = {
        "xyz": encode(np.rint(y * 32767 / radius).astype("<i2")),
        "radius": radius,
        "h1": fraction(h / scale) if len(h) else "",
        "scale": scale,
        "dims": x.shape[1],
    }
    if len(h) > 1:
        a, b = np.sort(h[:, 1] - h[:, 0])[-2:]
        record["ratio"] = round(b / a, 4)
        record["top"] = int(np.argmax(h[:, 1] - h[:, 0]))
    return record


def fitted(p, true):
    sign, shift = alignment(p, true)
    mapped = (sign * p + shift) % TAU
    agreement = circular_agreement(p, true, ranks=False)
    np.testing.assert_allclose(np.mean(np.cos(mapped - true)), agreement, atol=1e-8)
    return {
        "fit": fraction(mapped / TAU),
        "agreement": round(agreement, 6),
        "rank": round(circular_agreement(p, true), 6),
    }


def store_labels(p, grad, panel):
    obj = {"n": len(p), "clouds": {}}
    if panel in ("cycle", "mixed"):
        obj["true"] = fraction((p % TAU) / TAU)
    if panel in ("arc", "mixed", "gradient_noise"):
        obj["gradient"] = fraction(grad)
    return obj


def small(seed, panel, preview=False):
    independent = seed in fresh.DRAWS
    if independent:
        with np.load(fresh.ARCHIVE / f"{seed}.npz") as labels:
            p, grad = labels["true"].astype(float), labels["gradient"]
    else:
        key = ring.CONDITIONS[("shuffle", "arc", "cycle", "mixed").index(panel)]
        with np.load(INPUTS / f"{key}_{seed}.truth.npz") as labels:
            p, grad = labels["phase"].astype(float), labels["arc"]
    sample = store_labels(p, grad, panel)
    for method, name in SMALL.items():
        path = confirmation.path_for(seed, panel, method) if independent else ring.FOLDER / f"{key}_{seed}_{method}.npz"
        with np.load(path) as archive:
            scores, h = verify_scores(archive, ring.N + 1)
            point = cloud(archive["xyz"], h)
        point.update(p=ring.pvalue(scores), scores=encode(scores.astype("<f4")))
        if independent and "true" in sample and not preview:
            with np.load(confirmation.ANGLES / path.name) as data:
                if data["status"].item() == "ok":
                    point.update(fitted(data["phase"], p))
        sample["clouds"][name] = point
    return sample


def large(seed, panel):
    p = truth(seed)
    sample = store_labels(p, gradient(seed)[0], panel)
    for method, name in LARGE.items():
        from .run import path_for

        if not path_for(seed, panel, method).is_file():
            continue
        fit, meta = read(seed, method, panel)
        point = cloud(fit["xyz"], fit["h1"])
        point.update(fitted(fit["phase"], p))
        if panel == "mixed":
            point["leakage"] = round(meta["leakage"], 7)
        sample["clouds"][name] = point
    return sample


def record(seed, panels, sampler, **kw):
    return {k: sampler(seed, k, **kw) for k in panels}


def generate(preview=False):
    samples = {}
    names = {}
    for seed in (DEVELOP,) if preview else ring.SEEDS:
        samples[seed] = record(seed, PANELS, small)
    for seed in (fresh.DRAWS[0],) if preview else fresh.DRAWS:
        samples[seed] = record(seed, (*PANELS, "gradient_noise"), small, preview=preview)
    selected = list(select(internal_only=preview))
    for row in selected:
        label = f"{row['split']} · {row['criterion']} {row['panel']}"
        names.setdefault(row["seed"], []).append(label)
    names[DEVELOP] = ["development"]
    bigger = {seed: record(seed, ("cycle", "mixed"), large) for seed in names}
    summaries = [] if preview else tables.read("ring_summary.csv")
    data = {
        "large": bigger,
        "small": samples,
        "examples": names,
        "panels": NAMES,
        "palette": PALETTE,
        "gradient": [to_hex(colormaps["viridis"](x)) for x in np.linspace(0, 1, 33)],
        "counts": [
            {
                "panel": r["panel"],
                "split": r["split"],
                "method": SMALL[r["method"]],
                "calls": int(r["calls"]),
                "n": int(r["draws"]),
            }
            for r in summaries
            if r["method"] in SMALL and r["split"] in ("confirmation", "reanalysis")
        ],
    }
    page = Path(__file__).with_name("view.html").read_text()
    if page.count("@@DATA@@") != 1:
        raise ValueError("Missing data placeholder")
    target = BASE / "preview" / "index.html" if preview else OUTPUT
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(
        page.replace("@@DATA@@", json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    )
    print(target, target.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    generate(parser.parse_args().preview)
