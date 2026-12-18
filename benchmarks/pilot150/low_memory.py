"""Optional low-memory exact F3 H1 calculation for dense, long-lived loops."""

import ctypes as ct
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from filelock import FileLock
from scipy.spatial.distance import pdist, squareform

from ..storage import sha256
from .data import BASE


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_name("lune.cpp")
    folder = BASE / "compiled"
    folder.mkdir(parents=True, exist_ok=True)
    lib = folder / ("h1-" + sha256(source)[:20] + ".so")
    with FileLock(str(lib) + ".lock"):
        if not lib.exists():
            mode = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            tmp = lib.with_suffix(".tmp")
            subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", mode, str(source), "-o", str(tmp)], check=True)
            tmp.replace(lib)
    obj = ct.CDLL(str(lib))
    obj.h1.argtypes = (ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p)
    obj.h1.restype = ct.c_int
    return obj


def intervals(distance, *, representative=False, max_cells=3000):
    """Keep the 3,000-cell pilot limit by default. The native solver supports up to 10,000."""
    n = len(distance)
    d = np.ascontiguousarray(distance, dtype=np.float32)
    if (
        d.shape != (n, n)
        or not (3 <= n <= max_cells <= 10000)
        or not np.isfinite(d).all()
        or d.min() < 0
        or np.any(d.diagonal())
    ):
        raise ValueError("Invalid precomputed dissimilarity")
    if not np.array_equal(d, d.T):
        raise ValueError("Expected symmetric distances")
    out = np.empty((n * 12, 2), np.float32)
    cochain = np.zeros((n, n), np.int8) if representative else None
    count = library().h1(n, d.ctypes.data, out.ctypes.data, len(out), cochain.ctypes.data if representative else None)
    if count < 0:
        raise ValueError(f"F3 computation failed with code {count}")
    diag = out[:count].astype(float)
    return diag[np.lexsort(diag.T)], cochain


def diagram(points):
    d = pdist(points)
    h, _ = intervals(squareform(d.astype(np.float32)))
    return h, float(d.max())


def top_class(points, *, max_cells=3000):
    d = squareform(pdist(points))
    h, c = intervals(d, representative=True, max_cells=max_cells)
    if not len(h):
        raise ValueError("No H1 class")
    life = h[:, 1] - h[:, 0]
    index = int(np.argmax(life))
    eps = h[index].mean()
    # Only replace a large direct fit if its top class is completely unambiguous.
    unique = (
        np.sum(life == life.max()) == 1
        and np.sum(h[:, 1] == h[index, 1]) == 1
        and np.sum((h[:, 0] <= eps) & (eps < h[:, 1])) == 1
    )
    if not unique or np.any((d <= eps) != (d.astype(np.float32).astype(float) <= eps)):
        return None
    i, j = np.nonzero(np.tril(c, -1))
    cocycle = np.column_stack((i, j, c[i, j] % 3))
    if not len(cocycle):
        raise ValueError("Empty cochain at selected scale")
    cocycles = [None] * len(h)
    cocycles[index] = cocycle
    return {"dperm2all": d, "dgms": [None, h], "cocycles": [None, cocycles]}
