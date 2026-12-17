"""Obtain only the public count and annotation files used in the three comparisons."""

import argparse
import subprocess

from .fibroblasts import COMPRESSED, DATA, EXPECTED, FILENAME, UPSTREAM
from .prostate import ANNOTATIONS, COUNTS, LABEL_HASH, URL
from .storage import DOWNLOADS, sha256


def fibroblasts():
    from chunter.data_utils import download_verified

    for path in (DATA / FILENAME, DOWNLOADS / FILENAME):
        if path.exists() and sha256(path) == EXPECTED:
            return path
    return download_verified(
        [UPSTREAM, f"https://zenodo.org/api/records/12517650/files/{FILENAME}.gz/content"],
        DOWNLOADS / f"{FILENAME}.gz",
        COMPRESSED,
    )


def geo(name, expected):
    """Resume an incomplete GEO transfer from the official HTTP range endpoint."""
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    dest = DOWNLOADS / name
    if dest.exists():
        if sha256(dest) != expected:
            raise ValueError(f"Inspect the existing file with an unexpected checksum: {dest}")
        return dest
    partial = DOWNLOADS / (name + ".part")
    if not partial.exists() or sha256(partial) != expected:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--show-error",
                "--retry",
                "4",
                "--retry-all-errors",
                "--connect-timeout",
                "30",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                URL + name,
            ],
            check=True,
        )
    if sha256(partial) != expected:
        raise ValueError(f"Unexpected GEO checksum. Inspect {partial}")
    partial.replace(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("cap", "prostate"))
    args = parser.parse_args()
    if args.only != "prostate":
        print(fibroblasts(), flush=True)
    if args.only != "cap":
        from .geo_counts import COUNT_HASH

        print(geo(ANNOTATIONS, LABEL_HASH), flush=True)
        print(geo(COUNTS, COUNT_HASH), flush=True)
