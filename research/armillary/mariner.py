"""Measure receptor and query information available before a docking call.

Unlike a pose selector, Mariner does not load or invoke a scoring model.
It describes the empty box, chemical opportunities and a starting conformer.
The query descriptors use internal distances and shape. Moving or rotating
the starting conformer in the receptor frame leaves them unchanged.
"""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.distance import pdist
from docking.tributary import chemistry
from research.tributary.sample import packet
from research.tributary.kit import Training, load, write, digest, sha
from . import sextant
from .samples import require

GROUPS = (
    ("apolar", (0, 1, 10, 12, 13)),
    ("aromatic", (1,)),
    ("donor", (4, 6, 8, 15)),
    ("acceptor", (5, 7, 8, 9, 15)),
    ("cation", (6,)),
    ("anion", (9,)),
    ("metal", (5, 7, 8, 9, 15)),
)
MOL = [
    "atoms",
    "symmetry",
    "rotors",
    "rotor_density",
    "rings",
    "macrocycle",
    "long_arm",
    "diameter",
    "radius",
    "flatness",
    "length",
    "charged",
    "neutral_polar",
    *("query_" + k for k, _ in GROUPS),
]
SITE = [
    "width",
    "depth",
    "height",
    "fraction_inside",
    "density",
    "backbone",
    "residues",
    "cofactor",
    "metals",
    "balance",
    "volume_count",
    "volume_strength",
    "volume_depth",
    "offset",
    "spread",
    "outlying",
    "concentration",
    *(
        f"{role}_{s}"
        for role, _ in GROUPS
        for s in ("count", "quality", "buried", "strong")
    ),
]
PAIR = [
    "diameter_ratio",
    "occupation",
    "match",
    "excess",
    *("opportunity_" + k for k, _ in GROUPS),
]
NAMES = MOL + SITE + PAIR


def describe(query, sites):
    s = query
    n = len(s.ligand)
    pos = s.ligand[:, :3]
    types = s.ligand[:, 3]
    shape = np.linalg.eigvalsh(np.cov(pos.T, bias=True))
    shape = np.sqrt(np.maximum(shape, 0.0))
    lengths = pdist(pos)
    rings = s.mol.GetRingInfo().AtomRings()
    arms = [min(len(h[5:]), n - len(h[5:])) for h in s.hinges]
    q = np.array([np.isin(types, ls).sum() for _, ls in GROUPS], float)
    molecular = [
        n,
        np.log1p(len(s.symmetry)),
        len(s.hinges),
        len(s.hinges) / n,
        len(rings),
        max(map(len, rings), default=0),
        max(arms, default=0) / n,
        max(lengths),
        np.linalg.norm(shape),
        shape[0] / max(shape[2], 0.1),
        shape[2] - shape[1],
        q[4] + q[5],
        np.isin(types, (4, 5, 7, 8, 15)).sum(),
        *q,
    ]
    center, span = s.box
    atoms = s.protein
    normalized = 2.0 * (atoms[:, :3] - center) / span
    box = np.max(np.abs(normalized), axis=1) <= 1.0
    region = atoms[box]
    density = len(region) / np.prod(span)
    radial = sites[:, :3] - center
    vol = sites[sites[:, 3] == 0]
    strength = sites[:, 4]
    total = max(0.01, strength.sum())
    avg = strength @ radial / total
    dist = np.linalg.norm(radial - avg, axis=1)
    ns = max(len(sites), 1)
    bins = np.bincount(sites[:, 3].astype(int), weights=strength, minlength=8)[1:]
    role = []
    for i in range(1, len(GROUPS) + 1):
        subset = sites[sites[:, 3] == i]
        role.extend(
            [
                len(subset),
                subset[:, 4].sum(),
                subset[:, 4] @ subset[:, 5],
                subset[:, 4].max(initial=0.0),
            ]
        )
    pocket = [
        *sorted(span),
        box.mean(),
        density,
        region[:, 5].sum(),
        len(np.unique(region[:, 6])),
        region[:, 7].sum(),
        (region[:, 3] == 14).sum(),
        (region[:, 3] == 6).sum() - (region[:, 3] == 9).sum(),
        len(vol),
        vol[:, 4].sum(),
        vol[:, 4] @ vol[:, 5],
        np.linalg.norm(avg),
        strength @ dist / total,
        strength @ np.clip(dist - 5.0, 0.0, 4.0) / total,
        (strength @ strength) / ns,
        *role,
    ]
    a = q / max(q.sum(), 0.1)
    b = bins / max(bins.sum(), 0.1)
    joint = [
        max(lengths) / max(span),
        n / max(1, len(vol)),
        np.sqrt(a * b).sum(),
        (np.maximum(0.0, a - b)).sum(),
        *np.minimum(bins, q),
    ]
    v = np.array([*molecular, *pocket, *joint], float)
    require(len(v) == len(NAMES) and np.isfinite(v).all(), "Invalid input features")
    return v


def init(kit):
    global _t
    _t = packet(kit)


def one(i):
    q = chemistry.prepare(*_t.inputs(_t.ids[i]))
    sites = sextant._sextant.scan(q.protein, q.box)
    return describe(q, sites).tolist()


def run(kit, out, workers):
    with Training(kit) as t:
        data = t.provenance()
        n = len(t.ids)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(kit,)) as pool:
        matrix = list(pool.map(one, range(n), chunksize=7))
    write(
        out,
        dict(
            data=data,
            site=sextant.source(),
            source=sha(__file__),
            names=NAMES,
            features=matrix,
            values=digest(matrix),
        ),
    )
    print(n, len(NAMES), "input-only descriptors", flush=True)


def read(t, path):
    stamp = load(path)
    require(
        stamp["source"] == sha(__file__)
        and stamp["site"] == sextant.source()
        and stamp["data"] == t.provenance()
        and stamp["names"] == NAMES
        and stamp["values"] == digest(stamp["features"]),
        "Different input table",
    )
    z = np.asarray(stamp["features"], float)
    require(
        z.shape == (len(t.ids), len(NAMES)) and np.isfinite(z).all(),
        "Invalid descriptors",
    )
    return z, digest(stamp)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("kit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, required=True)
    run(**vars(p.parse_args()))
