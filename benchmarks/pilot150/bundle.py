"""Archive only the synthetic inputs, arrays, labels and audit trail for this experiment."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from ..storage import FITS, INPUTS, WORK, sha256
from . import confirmation, fresh, replication, ring
from .data import BASE
from .generate import CALIBRATION, EVALUATION
from .plan import scheduled
from .reader import Pilot
from .records import require
from .run import path_for
from .tables import OUT

TARGET = BASE / "pilot150-reanalysis.zip"
MODULE = Path(__file__).parent


def payload():
    yield MODULE / "reader.py", "reader.py"
    yield MODULE / "REANALYSIS.md", "README.md"
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name.endswith((".csv", ".gz", ".tex", ".json")):
            yield p, "tables/" + p.relative_to(OUT).as_posix()
    for name in ("manifold_150.npz", "manifold_150.json", "half_panel.npz", "half_panel.json"):
        yield MODULE.parent / "figures" / "embedding" / name, "embedding/" + name
    for p in sorted([*MODULE.glob("*.md"), *MODULE.glob("*.sha256"), MODULE / "screening.tsv"]):
        yield p, "protocols/" + p.name
    for seed in ring.SEEDS:
        for kind in ("circle", "mixed", *ring.CONDITIONS):
            key = f"{kind}_{seed}"
            for extension in (".npz", ".truth.npz"):
                f = INPUTS / (key + extension)
                yield f, f.relative_to(WORK).as_posix()
            if kind in ring.CONDITIONS:
                for f in (FITS / key / "chunter.npz", FITS / key / "chunter.json", WORK / "nulls" / (key + ".npz")):
                    yield f, f.relative_to(WORK).as_posix()
    for s, p, m in sorted(scheduled()):
        f = path_for(s, p, m)
        for file in (f, f.with_suffix(".json")):
            yield file, file.relative_to(WORK).as_posix()
    for folder, n in [
        (fresh.ARCHIVE, len(fresh.DRAWS) + 1),
        (ring.FOLDER, 320),
        (BASE / "independent", len(CALIBRATION + EVALUATION) + 1),
        (BASE / "labels", len(EVALUATION) + 1),
        (replication.FOLDER, 198),
        (confirmation.FOLDER, 2500),
        (confirmation.ANGLES, 1000),
    ]:
        files = sorted(folder.glob("*.npz"))
        require(len(files) == n, f"Unexpected count in {folder}")
        for f in files:
            yield f, f.relative_to(WORK).as_posix()
            if folder in (fresh.ARCHIVE, BASE / "independent"):
                g = f.with_suffix(".json")
                yield g, g.relative_to(WORK).as_posix()


def build():
    folder = TARGET.parent
    temp = folder / (TARGET.name + ".tmp")
    hashes = {}
    with ZipFile(temp, "w", allowZip64=True) as archive:
        for path, key in payload():
            if key in hashes or ".." in Path(key).parts or not path.is_file():
                raise ValueError((path, key))
            buf = path.read_bytes()
            hashes[key] = hashlib.sha256(buf).hexdigest()
            archive.writestr(key, buf, compress_type=ZIP_STORED if path.suffix in (".npz", ".gz") else ZIP_DEFLATED)
        archive.writestr("manifest.json", json.dumps(hashes, sort_keys=True, indent=2), compress_type=ZIP_DEFLATED)
    with Pilot(temp) as pilot:
        print("Verified payloads", pilot.verify())
        for panel in fresh.PANELS:
            result = pilot.small(panel=panel)
            require(result["counts"].shape == (600, len(result["genes"])), panel)
            require(pilot.diagram(result).shape[1] == 2, panel)
        for panel in replication.ORDER:
            x = pilot.large(panel=panel, method=replication.DIFFUSION)
            d = pilot.permutations(panel=panel)
            np.testing.assert_allclose(x["xyz"], d["xyz"], atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(x["h1"][np.lexsort(x["h1"].T)], pilot.diagram(d))
        require(len(pilot.table("ring_by_draw")) == 2900, "Missing detection records")
    temp.replace(TARGET)
    TARGET.with_suffix(".sha256").write_text(sha256(TARGET) + "  " + TARGET.name + "\n")
    print(TARGET, TARGET.stat().st_size)


if __name__ == "__main__":
    build()
