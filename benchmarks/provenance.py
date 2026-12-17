"""Check package provenance and regenerate blinded inputs in a temporary work area."""

import argparse
import base64
import os
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

from .storage import DOWNLOADS, HERE, INPUTS, OUT, ROOT, WORK, sha256, write_json

PRISMA = "b7bc40b7277654b917f0dae45f65935fdd3328d4"


def check_software():
    repo = WORK / "upstream/scPrisma"

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    if git("rev-parse", "HEAD") != PRISMA or git("diff", "--name-only", PRISMA, "--", "scPrisma", "setup.py"):
        raise ValueError("scPrisma source differs from the protocol")
    versions = {}
    for name in ("velocycle", "scPrisma"):
        dist = metadata.distribution(name)
        files = {}
        for src in dist.files:
            if src.suffix != ".py":
                continue
            path = Path(src.locate())
            hexdigest = sha256(path)
            b64 = base64.urlsafe_b64encode(bytes.fromhex(hexdigest)).decode().rstrip("=")
            if src.hash is None or src.hash.mode != "sha256" or src.hash.value != b64:
                raise ValueError(f"Wheel RECORD disagreement for {src}")
            if name == "scPrisma" and sha256(repo / src) != hexdigest:
                raise ValueError(f"Commit disagreement for {src}")
            files[str(src)] = hexdigest
        if len(files) != {"velocycle": 11, "scPrisma": 12}[name]:
            raise ValueError(f"Unexpected installation for {name}")
        versions[name] = {"version": dist.version, "sha256": files}
    versions["scPrisma"]["commit"] = PRISMA
    return versions


def compare_inputs(fresh, original):
    """Require identical files and complete coverage in both directions."""
    expected = {path.name: path for path in original.glob("*") if not path.name.startswith(".")}
    found = {path.name: path for path in fresh.glob("*") if not path.name.startswith(".")}
    if not found or set(found) != set(expected):
        raise ValueError(
            f"Incomplete regeneration in {fresh.name}. Difference {sorted(found.keys() ^ expected.keys())}"
        )
    checks = {}
    for name in sorted(found):
        digest = sha256(found[name])
        if digest != sha256(expected[name]):
            raise ValueError(f"Fresh data differ for {name}")
        checks[name] = digest
    return checks


def replay(python, modules):
    """Replay from deposited data only. Never overwrite the campaign's input files."""
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        folder = Path(tmp)
        (folder / "downloads").symlink_to(DOWNLOADS, target_is_directory=True)
        environment = {**os.environ, "CHUNTER_WORK": tmp}
        for module in modules:
            subprocess.run([python, "-m", "benchmarks." + module], cwd=ROOT, env=environment, check=True)
        primary = compare_inputs(folder / "inputs", INPUTS)
        # The pooled preparation must read its L1 references from this fresh reconstruction.
        subprocess.run([python, "-m", "benchmarks.luminal", "prepare"], cwd=ROOT, env=environment, check=True)
        pooled = compare_inputs(folder / "luminal/inputs", WORK / "luminal/inputs")
    return primary, pooled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable, help="Optional fresh interpreter with the same lock")
    parser.add_argument("--software-only", action="store_true")
    args = parser.parse_args()
    packages = check_software()
    print("Validated installed Python modules", {k: len(v["sha256"]) for k, v in packages.items()}, flush=True)
    if not args.software_only:
        modules = ["simulate", "fibroblasts", "prostate"]
        fingerprints, pooled = replay(str(Path(args.python).absolute()), modules)
        report = {
            "packages": packages,
            "input_replay": fingerprints,
            "luminal_replay": pooled,
            "scripts": {s: sha256(HERE / (s + ".py")) for s in modules + ["geo_counts", "storage", "luminal"]},
        }
        write_json(OUT / "provenance.json", report)
        print("Fresh input checksums match", len(fingerprints), "primary and", len(pooled), "pooled files")
