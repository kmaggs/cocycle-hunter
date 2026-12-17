"""Paired orthographic displays of an observed L1 draw. Only colors use stage labels."""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

HERE = Path(__file__).resolve().parent
DIRECTORY = HERE / "figures" / "embedding"
INK, MUTED = "#122f46", "#405e70"
COLORS = [
    "#192438",
    "#f6ad27",
    "#ef7321",
    "#d4384a",
    "#8d164e",
    "#7f43cb",
    "#5e67d8",
    "#378adb",
    "#00a5ba",
    "#009880",
    "#056659",
]
STEMS = ("androgen", "androgen_29")
VIEWS = ((-23, 31), (0, 90))


def load(stem):
    path = DIRECTORY / (stem + ".npz")
    info = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Changed androgen coordinates")
    with np.load(path, allow_pickle=False) as f:
        d = dict(f)
    if any(d[k].shape != (1100, 3) or not np.isfinite(d[k]).all() for k in ("pca", "diffusion")):
        raise ValueError("Unexpected geometry")
    if len(set(d["id_hash"])) != 1100 or not np.all(np.bincount(d["stage"]) == 100):
        raise ValueError("Unexpected cells")
    return d, info


def camera(az, elev):
    a, b = np.radians([az, elev])
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    return np.array([[ca, sa, 0], [-sa * sb, ca * sb, cb], [sa * cb, -ca * cb, sb]]).T


def page(data, view=0, *, subtitle=None, pc_caption=None):
    d, info = data
    fig = plt.figure(figsize=(11.3, 6.55), facecolor="white")

    def text(x, y, msg, size=11, color=INK, weight="normal", ha="left"):
        fig.text(x, y, msg, fontsize=size, color=color, weight=weight, ha=ha, va="center")

    text(0.036, 0.944, "Androgen response during prostate regeneration", 18, weight="bold")
    text(
        0.036,
        0.887,
        subtitle or f"1,100 L1 cells   /   {info['genes']} genes   /   100 cells per stage   /   Draw 49001",
        11,
        MUTED,
    )
    text(0.964, 0.941, ["3D view", "Axes 1 and 2"][view], 11, MUTED, ha="right")
    mat = camera(*VIEWS[view])
    for i, (name, key, label) in enumerate(
        [("Principal components", "pca", "PC"), ("Diffusion coordinates", "diffusion", "D")]
    ):
        mid = 0.257 + 0.486 * i
        text(mid, 0.803, name, 14, weight="bold", ha="center")
        sub = (
            (pc_caption or f"PC1–3 explain {sum(info['explained']):.1%} of variance")
            if i == 0
            else "10 neighbors in PC1–3  ·  One diffusion step"
        )
        text(mid, 0.757, sub, 10, MUTED, ha="center")
        ax = fig.add_axes([mid - 0.224, 0.164, 0.448, 0.566])
        ax.set_axis_off()
        xyz = np.einsum("ik,kj->ij", d[key], mat)
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid projection")
        order = np.argsort(xyz[:, 2])
        xy = xyz[order, :2]
        xy -= 0.5 * (xy.min(0) + xy.max(0))
        xy /= max(np.ptp(xy, axis=0) / np.array([1.45, 1]))
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlim=(-0.79, 0.79), ylim=(-0.535, 0.535))
        ax.scatter(*xy.T, c=np.asarray(COLORS)[d["stage"][order]], alpha=0.76, s=12, linewidths=0)
        origin = np.array([-0.68, 0.59])
        for j, vec in enumerate(mat[:, :2]):
            if np.linalg.norm(vec) < 0.05:
                continue
            end = origin + vec * 0.074
            ax.plot(*np.stack([origin, end]).T, linewidth=1.0, color=MUTED, clip_on=False)
            ax.text(*(origin + vec * 0.12), label + str(j + 1), ha="center", va="center", fontsize=8.2, color=MUTED)
    for i, (s, c) in enumerate(zip(info["stages"], COLORS, strict=True)):
        x = 0.067 + i * 0.080 + 0.023 * (i > 0) + 0.034 * (i > 4)
        text(x, 0.113, "●", 14, c, ha="right")
        text(x + 0.009, 0.113, s, 10.7)
    text(
        0.5,
        0.043,
        "C = days after castration      •      R = days after androgen add-back      •      Each dot is one cell",
        10,
        MUTED,
        ha="center",
    )
    return fig


def payload(d, title, subtitle, pc, cohort):
    sample = {k: d[k].tolist() for k in ("stage", "library") if k in d}
    for key in ("pca", "diffusion"):
        sample[key] = [[float(f"{v:.9g}") for v in row] for row in d[key]]
        np.testing.assert_allclose(sample[key], d[key], rtol=6e-9, atol=0)
    return {**sample, "title": title, "subtitle": subtitle, "cohort": cohort, "pc": pc}


def examples():
    records = [load(stem) for stem in STEMS]
    for key in ("stage", "library", "id_hash"):
        np.testing.assert_array_equal(records[0][0][key], records[1][0][key])
    if records[0][1]["stages"] != records[1][1]["stages"]:
        raise ValueError("Unmatched stage labels")
    return {
        "examples": [
            payload(
                d,
                f"{info['genes']} genes · {name}",
                "1,100 L1 cells  ·  100 cells per stage  ·  22 libraries  ·  Draw 49001  ·  Log-normalized UMI counts",
                f"PC1–3 explain {sum(info['explained']):.1%} of variance",
                "L1",
            )
            for (d, info), name in zip(records, ("Primary", "Figure 5 gene panel"), strict=True)
        ],
        "labels": records[0][1]["stages"],
        "colors": COLORS,
        "dark": [
            "#f0f5fc",
            "#ffcc46",
            "#ff9133",
            "#f44c5e",
            "#c94586",
            "#bb78fa",
            "#9597ff",
            "#45a2f9",
            "#33cad5",
            "#16b296",
            "#55df9f",
        ],
    }


def interactive(data, dest):
    source = (HERE / "androgen_view.html").read_text()
    if source.count("__ANDROGEN_DATA__") != 1:
        raise ValueError("Viewer template")
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    dest.write_text(source.replace("__ANDROGEN_DATA__", raw))


def main():
    interactive(examples(), HERE / "output/androgen.html")
    with PdfPages(HERE / "output/pdf/androgen.pdf", metadata={"CreationDate": None}) as pdf:
        for stem in STEMS:
            for view in range(len(VIEWS)):
                fig = page(load(stem), view)
                pdf.savefig(fig)
                fig.savefig(DIRECTORY / (stem + ("_axes" if view else "") + ".png"), dpi=140)
                plt.close(fig)


if __name__ == "__main__":
    main()
