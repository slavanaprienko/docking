"""Measure pose agreement between two shortlists in one receptor frame.

For the fixed-correspondence control use identical input atom indices.
The symmetry-aware control minimizes the ligand RMSD over its valid maps.
A single source can contribute at most one vote at each pose.
"""

import argparse
from pathlib import Path
import time
import numpy as np
from research.tributary.kit import Training, digest, load, sha, write
from .samples import read, require


def geometry(x, maps=()):
    m, n, _ = x.shape
    centers = x.mean(1)
    diff = centers[:, None] - centers
    centroid = np.einsum("ijk,ijk->ij", diff, diff)
    # Preserve the receptor coordinate frame. Never fit a rigid alignment.
    v = (x - centers.mean(0)).reshape(m, -1)
    norms = np.einsum("ij,ij->i", v, v)
    corr = v @ v.T
    for order in maps:
        corr = np.maximum(corr, v @ xshift(x, centers, order))
    d2 = np.maximum((norms[:, None] + norms[None] - 2 * corr) / n, 0)
    np.fill_diagonal(d2, 0)
    return np.stack((d2, centroid))


def xshift(x, centers, order):
    return np.ascontiguousarray(x[:, order] - centers.mean(0)).reshape(len(x), -1).T


def run(kit, cache, out):
    with Training(kit) as t:
        s = read(t, cache)
        tic = time.monotonic()
        m = np.full((len(s.case), 2, 19, 19), np.inf, np.float32)
        for i in range(len(s.case)):
            use = np.flatnonzero(s.row[i] >= 0)
            v = geometry(s.coords(i))
            for k in range(2):
                m[i, k][np.ix_(use, use)] = v[k]
        out.mkdir(exist_ok=False)
        np.save(out / "d2.npy", m, allow_pickle=False)
        write(
            out / "header.json",
            dict(
                source=sha(__file__),
                samples=digest(s.certificate),
                matrix=sha(out / "d2.npy"),
                seconds=time.monotonic() - tic,
            ),
        )


def read_matrix(s, path):
    meta = load(path / "header.json")
    require(
        meta["source"] == sha(__file__)
        and meta["samples"] == digest(s.certificate)
        and meta["matrix"] == sha(path / "d2.npy"),
        "Changed distances",
    )
    return np.load(path / "d2.npy", mmap_mode="r", allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for f in ("kit", "cache", "out"):
        parser.add_argument(f, type=Path)
    run(**vars(parser.parse_args()))
