"""Caliper. Compare a candidate's occupied space to the supplied box.

There is no fixed margin or assumed size of a molecule defining the box.
The model sees only the measured gaps to the six faces of the input region.
"""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import logsumexp

from docking.tributary.chemistry import box_vectors
from research.tributary.kit import Training, digest, sha, write, load
from . import capsule, sundog
from .samples import require

POINT = 5
FACE = 15
WIDTH = POINT + 2 * FACE
STRESS = ("original", "cube", "shift")


def radial(delta):
    r2 = np.sum(delta**2, axis=-1)
    return [np.sqrt(r2), r2, 1.0 / (1.0 + r2), np.exp(-r2 / 8.0), np.abs(delta).max(-1)]


def face_terms(lo, hi, size):
    offset = (lo + hi) * 0.5
    span = hi - lo
    margins = np.column_stack((size[None] * 0.5 - hi, size[None] * 0.5 + lo))
    gap = size - span
    # Variation about the common padding, whatever value it might have.
    diff = gap - gap.mean(1, keepdims=True)
    half = size / 2
    ratios = np.maximum(np.abs(lo), np.abs(hi)) / half
    return [
        *radial(offset),
        np.std(gap, axis=1),
        np.mean(np.abs(diff), axis=1),
        np.max(np.abs(diff), axis=1),
        margins.std(1),
        margins.min(1),
        np.max(ratios, axis=1),
        np.mean(ratios**2, axis=1),
        np.sum(np.maximum(-margins, 0), axis=1),
        np.sum((offset / half) ** 2, axis=1),
        np.sum((size - size.mean()) * (span - span.mean(1, keepdims=True)), axis=1),
    ]


def measure(x, box, mode="original"):
    require(
        mode in STRESS
        and box.shape == (2, 3)
        and np.isfinite(box).all()
        and (box[1] > 0).all()
        and x.ndim == 3
        and x.shape[2] == 3
        and x.shape[1] > 0,
        "Invalid pocket or placement",
    )
    center, size = box
    if mode == "cube":
        size = np.full(3, np.prod(size) ** (1.0 / 3.0))
    if mode == "shift":
        center = center + np.array([1.0, 2.0, -3.0]) / np.sqrt(14.0)
    y = x - center
    # Soft bounds average over atoms within roughly one Angstrom of the edge.
    # The log-count normalization is identical at both ends of every axis.
    n = np.log(x.shape[1])
    low = n - logsumexp(-y, axis=1)
    high = logsumexp(y, axis=1) - n
    table = np.column_stack(
        [
            *radial(y.mean(axis=1)),
            *face_terms(y.min(1), y.max(1), size),
            *face_terms(low, high, size),
        ]
    ).astype(np.float32)
    require(
        table.shape == (len(x), WIDTH) and np.isfinite(table).all(), "Bad spatial terms"
    )
    return table


class Box:
    name = "envelope"
    width = WIDTH

    @staticmethod
    def columns():
        return dict(
            centroid=np.arange(POINT),
            midpoint=np.arange(POINT, 2 * POINT),
            extent=np.arange(POINT, POINT + FACE),
            soft=np.arange(POINT + FACE, WIDTH),
            all=np.arange(WIDTH),
        )

    @staticmethod
    def provenance():
        return dict(
            code=sha(__file__), schema={k: v.tolist() for k, v in Box.columns().items()}
        )

    @staticmethod
    def measure(system, poses):
        return measure(poses, system.box)


def collect(t, base, s, rows):
    x = np.zeros((len(STRESS), len(s.x), WIDTH), np.float32)
    cube = 0
    for i, r in enumerate(rows):
        poses = capsule.get(base / "azimuth", r)
        box = box_vectors(t.data.read(t.ids[i], "box.json"))
        cube += int(np.ptp(box[1]) < 0.001)
        slots = s.grid[s.case == i, :9]
        ids = slots[slots >= 0]
        hit = poses["origin"] == 0
        require(
            np.array_equal(s.raw[ids], poses["raw"][hit])
            and np.array_equal(
                poses["fold"][hit],
                np.broadcast_to(s.fold[s.case == i, None], slots.shape)[slots >= 0],
            ),
            "Wrong orientation list",
        )
        for j, mode in enumerate(STRESS):
            x[j, ids] = measure(poses["xyz"][hit], box, mode)
    return x, cube


def run(kit, base, out):
    start = monotonic()
    with Training(kit) as t:
        s, rows, source = sundog.stamp(t, base)
        values, n = collect(t, base, s, rows)
    out.mkdir(exist_ok=False)
    p = out / "box.npy"
    np.save(p, values, allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            inputs=source,
            code=sha(__file__),
            modes=list(STRESS),
            cubic=n,
            file=sha(p),
            seconds=monotonic() - start,
        ),
    )
    print(values.shape, n, round(monotonic() - start, 2))


def read(t, base):
    s, ring, proof = sundog.read(t, base)
    folder = base / "caliper"
    stamp = load(folder / "manifest.json")
    require(
        stamp["code"] == sha(__file__)
        and stamp["inputs"]["table"] == digest(s.header)
        and stamp["modes"] == list(STRESS)
        and stamp["file"] == sha(folder / "box.npy"),
        "Mismatched spatial features",
    )
    x = np.load(folder / "box.npy", mmap_mode="r", allow_pickle=False)
    require(
        x.shape == (len(STRESS), len(s.x), WIDTH) and np.isfinite(x).all(),
        "Incomplete table",
    )
    return s, ring, x, dict(planes=proof, spatial=digest(stamp))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "base", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
