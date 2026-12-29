"""Measure contact geometry using explicit aromatic and carbonyl planes."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import numpy as np
from rdkit import Chem
from docking.tributary import chemistry
from docking.tributary.chemistry import K, RES
from research.tributary.kit import Training, digest, load, sha, write
from research.tributary.sample import packet
from . import _sundog, capsule, sundial
from .samples import require

PLANES = 144
WIDTH = 384
AROMATIC = {RES[k] for k in ("HIS", "PHE", "TRP", "TYR")}


def columns():
    distance = np.r_[
        np.arange(144).reshape(-1, 16)[:, :3].ravel(),
        144 + np.arange(240).reshape(-1, 6)[:, :2].ravel(),
    ]
    return dict(
        range=distance,
        planes=np.arange(144),
        atoms=np.arange(144, WIDTH),
        rings=np.r_[np.arange(144).reshape(3, 3, 16)[:2, :2].ravel(), 144:204, 264:324],
        all=np.arange(WIDTH),
    )


def cycles(ids, edges):
    """Enumerate the small aromatic cycles inside one protein residue."""
    found = set()

    def visit(path):
        if len(path) >= 5 and path[0] in edges[path[-1]]:
            found.add(tuple(sorted(path)))
            return
        if len(path) == 6:
            return
        for j in edges[path[-1]]:
            if j > path[0] and j not in path:
                visit((*path, j))

    for j in ids:
        visit((j,))
    return sorted(found)


def protein(data):
    out = []
    groups = {}
    kind = data[:, 3].astype(int)
    xyz = data[:, :3]
    for j, (group, het) in enumerate(data[:, 6:8].astype(int)):
        if not het:
            groups.setdefault(group, []).append(j)
    for members in groups.values():
        res = int(data[members[0], 4])
        if res in AROMATIC:
            ids = [
                j
                for j in members
                if not data[j, 5] and kind[j] in (K["ar"], K["NH"], K["NHx"])
            ]
            edges = {
                j: [
                    k
                    for k in ids
                    if j != k and 1.02 < np.linalg.norm(xyz[j] - xyz[k]) < 1.82
                ]
                for j in ids
            }
            for ring in cycles(ids, edges):
                out.append([int(any(kind[j] != K["ar"] for j in ring)), *ring])
        for a in members:
            if kind[a] != K["Cp"]:
                continue
            oxygen = [
                j
                for j in members
                if kind[j] in (K["O"], K["O-"])
                and np.linalg.norm(xyz[a] - xyz[j]) < 1.5
            ]
            neighbors = [
                j
                for j in members
                if kind[j] == K["C"] and 1.15 < np.linalg.norm(xyz[a] - xyz[j]) < 1.85
            ]
            # Avoid picking one of two equivalent carboxylate oxygens.
            if len(oxygen) == 1 and len(neighbors) == 1:
                out.append([2, a, oxygen[0], neighbors[0]])
    return out


def query(mol):
    result = []
    for ring in Chem.GetSymmSSSR(mol):
        ids = list(ring)
        atoms = [mol.GetAtomWithIdx(j) for j in ids]
        if 5 <= len(ids) <= 8 and all(a.GetIsAromatic() for a in atoms):
            result.append([int(any(a.GetAtomicNum() != 6 for a in atoms)), *ids])
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 6 or a.GetIsAromatic():
            continue
        oxy = []
        others = []
        for bond in a.GetBonds():
            other = bond.GetOtherAtom(a)
            if other.GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE:
                oxy.append(other.GetIdx())
            elif other.GetAtomicNum() == 8 and other.GetFormalCharge() < 0:
                oxy.append(other.GetIdx())
            else:
                others.append(other.GetIdx())
        if len(oxy) == 1 and 1 <= len(others) <= 2:
            if (
                mol.GetBondBetweenAtoms(a.GetIdx(), oxy[0]).GetBondType()
                == Chem.BondType.DOUBLE
            ):
                result.append([2, a.GetIdx(), oxy[0], *others])
    return result


def measure(system, xyz):
    p = protein(system.protein)
    q = query(system.mol)
    a = _sundog.measure(system.protein, system.ligand, p, q, xyz)
    require(
        a.shape == (len(xyz), WIDTH) and np.isfinite(a).all(), "Invalid group geometry"
    )
    return a, [len(p), len(q), sum(r[0] != 2 for r in p), sum(r[0] != 2 for r in q)]


def init(kit):
    global _t
    _t = packet(kit)


def task(i):
    source, rows, s, table = _job
    r = capsule.get(source, rows[i])
    sys = chemistry.prepare(*_t.inputs(_t.ids[i]))
    take = []
    ids = []
    for j in np.flatnonzero(s.case == i):
        sel = np.flatnonzero((r["origin"] == 0) & (r["fold"] == s.fold[j]))
        grid = s.grid[j, :9]
        chosen = grid[grid >= 0]
        require(np.array_equal(s.raw[chosen], r["raw"][sel]), "Missing orientation")
        take.extend(sel)
        ids.extend(chosen)
    x, counts = measure(sys, r["xyz"][take])
    table[ids] = x
    return [len(x), *counts]


def stamp(t, base):
    s = sundial.read(t, base / "early")
    meta = load(base / "azimuth/manifest.json")
    require(
        digest(meta) == s.header["input"]
        and [r["index"] for r in meta["rows"]] == list(range(len(t.ids))),
        "Unexpected parent list",
    )
    return (
        s,
        meta["rows"],
        dict(
            code=sha(__file__),
            native=sha(Path(__file__).with_suffix(".cpp")),
            table=digest(s.header),
            chemistry=sha(chemistry.__file__),
        ),
    )


def run(kit, base, out, workers):
    global _job
    start = monotonic()
    with Training(kit) as t:
        s, rows, control = stamp(t, base)
    out.mkdir(exist_ok=False)
    path = out / "planes.npy"
    a = np.lib.format.open_memmap(path, "w+", dtype="f", shape=(len(s.y), WIDTH))
    _job = base / "azimuth", rows, s, a
    counts = []
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(kit,), mp_context=mp.get_context("fork")
    ) as pool:
        for i, n in enumerate(pool.map(task, range(len(rows)), chunksize=4), 1):
            counts.append(n)
            if i == 1 or i % 500 == 0 or i == len(rows):
                print(i, round(monotonic() - start, 1), flush=True)
    a.flush()
    require(
        sum(c[0] for c in counts) == int((s.grid[:, :9] >= 0).sum()),
        "Missing orientation",
    )
    write(
        out / "manifest.json",
        dict(
            source=control,
            sha256=sha(path),
            counts=counts,
            seconds=monotonic() - start,
            workers=workers,
        ),
    )


def read(t, base):
    s, _, control = stamp(t, base)
    folder = base / "sundog"
    meta = load(folder / "manifest.json")
    path = folder / "planes.npy"
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        control == meta["source"]
        and meta["sha256"] == sha(path)
        and a.shape == (len(s.y), WIDTH)
        and np.isfinite(a).all(),
        "Unverified geometry",
    )
    return s, a, digest(meta)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
