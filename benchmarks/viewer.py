"""Build and independently check the offline prostate stage and triplet viewer."""

import json
from contextlib import ExitStack
from itertools import combinations

import numpy as np
import pandas as pd

from .audit import require
from .phase_metrics import rank_phase
from .recheck import check, stage_triples
from .regeneration import STAGES
from .run import CORE, MOUSE, tasks
from .statistics import triplet_signs
from .storage import HERE, OUT

VIEW = HERE / "output" / "prostate.html"
TEMPLATE = HERE / "prostate_view.html"
INSERT = "REPLACE_WITH_MEASURED_DATA"
TRIPLES = tuple(combinations(range(11), 3))


def describe(phase, stages):
    """Display one global reversal. Retain half-credit ties as distinct outcomes."""
    require(np.array_equal(np.bincount(stages), np.full(11, 100)), "viewer stage balance")
    z = np.array([np.mean(np.exp(1j * phase[stages == s])) for s in range(11)])
    require(np.all(np.abs(z) > 1e-12), "undefined stage direction")
    signs = triplet_signs(np.angle(z))
    orientation = 1 if signs.sum() >= 0 else -1
    # The positive orientation is chosen once for the entire fit and all 165 triples.
    code = "".join("+" if s > 0 else "-" if s < 0 else "=" for s in orientation * signs)
    score = code.count("+") + code.count("=") / 2
    check(score / 165, stage_triples(phase, stages), "viewer triplets")
    signed = orientation * np.angle(z / z[0])
    signed[0] = 0.0
    distance = abs(signed[4]) - abs(signed[10])
    require(np.array_equal(triplet_signs(signed), orientation * signs), "display orientation changed a triplet")
    return {
        "angle": signed.tolist(),
        "strength": np.abs(z).tolist(),
        "triples": code,
        "correct": score,
        "return": float(distance),
    }


def build_data(root=OUT):
    paired = pd.read_csv(root / "luminal/paired.csv").set_index(["task", "method"], verify_integrity=True)
    scores = pd.read_csv(root / "prostate.csv").set_index(["task", "method", "scale"], verify_integrity=True)
    expected = [
        (p, seed, m, scale) for p in MOUSE for seed in range(49001, 49021) for m in CORE for scale in ("rank", "native")
    ]
    payload = {"labels": STAGES, "triples": TRIPLES, "draws": {}, "panels": {}, "genes": {}}
    with ExitStack() as files:
        ref, alt, baseline, pool = [
            files.enter_context(np.load(folder / name))
            for name in ("references.npz", "estimates.npz")
            for folder in (root, root / "luminal")
        ]
        for p in MOUSE:
            for task in tasks(p):
                seed = int(task.rsplit("_", 1)[-1])
                stages = ref[task + "__stage"]
                check(stages, alt[task + "__stage"], task + " paired stages")
                payload["genes"][task] = [len(x[task + "__genes"]) for x in (ref, alt)]
                subtypes = alt[task + "__subtype"]
                draw = [np.bincount(stages[subtypes == t], minlength=11).tolist() for t in [2, 3]]
                require(payload["draws"].setdefault(seed, draw) == draw, "paired subtype composition")
                for method in CORE:
                    prior = paired.loc[(task, method)]
                    left, right = [archive[f"{task}__{method}__phase"] for archive in (baseline, pool)]
                    for mode in ("rank", "native"):
                        prefix = "" if mode == "rank" else "native_"
                        key = f"{p}/{method}/{mode}"
                        a, b = [describe(rank_phase(v) if mode == "rank" else v, stages) for v in (left, right)]
                        for side, result in (("l1", a), ("pooled", b)):
                            check(result["correct"] / 165, prior[prefix + side], key + " " + side)
                            check(result["return"], prior[prefix + "return_" + side], key + " distance")
                        observed = scores.loc[(task, method, mode)]
                        check(a["correct"] / 165, observed.triplets, key + " L1 chronology")
                        check(a["return"], observed.contrast, key + " L1 return")
                        payload["panels"].setdefault(key, {})[seed] = [a, b]
    require(
        all(seed in payload["panels"][f"{p}/{m}/{scale}"] for p, seed, m, scale in expected),
        "incomplete display data",
    )
    return payload


def render(payload):
    template = TEMPLATE.read_text()
    require(template.count(INSERT) == 1, "viewer template data slot")
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return template.replace(INSERT, data)


def verify_viewer(root=OUT):
    prefix, suffix = TEMPLATE.read_text().split(INSERT)
    output = VIEW.read_text()
    require(output.startswith(prefix) and output.endswith(suffix), "viewer template")
    stored = json.loads(output[len(prefix) : -len(suffix)])
    expected = json.loads(json.dumps(build_data(root)))
    displays = expected.pop("panels")
    actual = stored.pop("panels")
    require(stored == expected and set(actual) == set(displays), "viewer controls and labels")
    for name, group in displays.items():
        require(set(actual[name]) == set(group), "viewer draws")
        for seed, pair in group.items():
            for left, right in zip(pair, actual[name][seed], strict=True):
                require(set(left) == set(right) and left["triples"] == right["triples"], "viewer triple outcomes")
                for k in ["angle", "strength", "correct", "return"]:
                    np.testing.assert_allclose(left[k], right[k], rtol=0, atol=1e-11)
    print("Verified 320 paired displays and 105,600 individual triplet outcomes")


if __name__ == "__main__":
    VIEW.parent.mkdir(parents=True, exist_ok=True)
    VIEW.write_text(render(build_data()))
    verify_viewer()
