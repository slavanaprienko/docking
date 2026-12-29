"""Audit auxiliary atom assignments against the pinned fixed-frame evaluator.

The standard chemical maps preserve stereochemistry in a sanitized query.
The official geometry score compares two serialized structures and treats
some chemically equivalent terminal groups as interchangeable. Rebuild the
latter correspondence for atom supervision only. Never change the benchmark.
"""

from argparse import ArgumentParser
from pathlib import Path
from collections import Counter

import numpy as np
from rdkit import Chem, rdBase
from research.rapids import channel
from research.tributary.kit import Training, load, write, sha, digest


def pattern(mol):
    """Permit either bond order for adjacent terminal oxygen or nitrogen pairs."""
    probe = Chem.RWMol(mol)
    bonds = set()
    for center in mol.GetAtoms():
        terminal = []
        for bond in center.GetBonds():
            leaf = bond.GetOtherAtom(center)
            if (
                leaf.GetDegree() == 1
                and leaf.GetAtomicNum() in (7, 8)
                and bond.GetBondTypeAsDouble() in (1, 2)
            ):
                terminal.append(
                    (bond.GetBondTypeAsDouble(), bond.GetIdx(), leaf.GetIdx())
                )
        if {k for k, _, _ in terminal} == {1, 2}:
            for _, j, i in terminal:
                bonds.add(j)
                probe.GetAtomWithIdx(i).SetFormalCharge(0)
    for j in sorted(bonds):
        probe.ReplaceBond(j, Chem.BondFromSmarts("-,="))
    return probe.GetMol()


def assignments(probe, query):
    if probe.GetNumAtoms() != query.GetNumAtoms():
        raise ValueError("Different assay graphs")
    matches = query.GetSubstructMatches(
        pattern(probe), uniquify=False, useChirality=False, maxMatches=1000000
    )
    if not matches:
        return None
    # A returned permutation is in reference order. Rearrange the reference
    # coordinates to the order of the query, with no translation or rotation.
    return np.argsort(np.asarray(matches), axis=1)


def compare(positions, ref, permutations):
    n, a, _ = positions.shape
    low = np.full(n, np.inf)
    best = np.zeros((n, a))
    for order in permutations:
        d = np.sum((positions - ref[order]) ** 2, axis=2)
        total = d.sum(axis=1)
        change = total < low
        low[change] = total[change]
        best[change] = d[change]
    return np.sqrt(best)


def candidates(target, query):
    from posebusters.tools.molecules import (
        remove_all_charges_and_hydrogens,
        neutralize_atoms,
    )
    from rdkit.Chem.MolStandardize import rdMolStandardize

    a = Chem.RemoveHs(target, sanitize=False)
    b = Chem.RemoveHs(channel.frozen_graph(query), sanitize=False)
    yield "serialized", a, b
    yield (
        "uncharged",
        remove_all_charges_and_hydrogens(Chem.Mol(a)),
        remove_all_charges_and_hydrogens(Chem.Mol(b)),
    )
    yield "neutral", neutralize_atoms(Chem.Mol(a)), neutralize_atoms(Chem.Mol(b))
    transform = rdMolStandardize.TautomerEnumerator().Canonicalize
    yield "tautomer", transform(Chem.Mol(a)), transform(Chem.Mol(b))


def index(kit, base, out):
    from . import parhelion

    with Training(kit) as t:
        s, g, nq, off, _, key = parhelion.read(t, base)
        out.mkdir(exist_ok=False)
        p = out / "index.npz"
        np.savez(p, case=s.case, held=s.held, g=g, n=nq, off=off, d=s.d)
        write(
            out / "inputs.json", dict(data=t.provenance(), features=key, index=sha(p))
        )


def audit(kit, base, out, limit=0):
    if rdBase.rdkitVersion != "2024.09.1":
        raise ValueError("Run in the pinned scoring environment")
    stamp = load(out / "inputs.json")
    start = base / "parhelion"
    table = load(start / "manifest.json")
    if (
        digest(table) != stamp["features"]
        or sha(start / "xyz.npy") != table["files"]["xyz"]
        or sha(out / "index.npz") != stamp["index"]
    ):
        raise ValueError("Unverified case archive")
    with np.load(out / "index.npz", allow_pickle=False) as buf:
        case, held, g, n, off, d = [
            buf[k] for k in ("case", "held", "g", "n", "off", "d")
        ]
    xyz = np.load(start / "xyz.npy", mmap_mode="r", allow_pickle=False)
    initial = load(base / "atomtargets/manifest.json")
    if (
        sha(base / "atomtargets/errors.npy") != initial["archive"]
        or initial["source"]["study"] != stamp["features"]
    ):
        raise ValueError("Unverified baseline")
    before = np.load(base / "atomtargets/errors.npy", mmap_mode="r", allow_pickle=False)
    changed = np.full(off[-1], np.nan, np.float32)
    checks = Counter()
    biggest = 0.0
    unmatched = []
    with Training(kit) as t:
        if stamp["data"] != t.provenance():
            raise ValueError("Different data")
        for i, k in enumerate(t.ids[: limit or None]):
            rows = np.flatnonzero((case == i) & ~held)
            if not len(rows):
                continue
            q, _ = t.targets.molecule(t.inputs(k)[1])
            truth = Chem.MolFromMolBlock(
                t.data.read(k, "truth.sdf").decode(), sanitize=False, removeHs=False
            )
            ix = np.concatenate([np.arange(off[h], off[h + 1]) for h in rows])
            points = np.round(xyz[ix].reshape(-1, n[rows[0]], 3), 4)
            ids = g[rows]
            gold = d[ids[ids >= 0]]
            if not np.isfinite(gold).all() or len(gold) != len(points):
                raise ValueError("Missing fitting record")
            old = np.sqrt(np.mean(before[ix].reshape(len(points), -1) ** 2, axis=1))
            checks["poses"] += len(gold)
            checks["old_looser"] += int(((old <= 2) & (gold > 2)).sum())
            checks["old_tighter"] += int(((old > 2) & (gold <= 2)).sum())
            checks["old_changed"] += int((np.abs(old - gold) > 1.0e-3).sum())
            for tag, left, right in candidates(truth, q):
                maps = assignments(left, right)
                if maps is None:
                    continue
                err = compare(points, left.GetConformer().GetPositions(), maps)
                new = np.sqrt(np.mean(err**2, axis=1))
                maximum = max(abs(new - gold))
                if maximum > 1.0e-6:
                    # A disagreement must be investigated. Do not search for a
                    # favorable permutation or alignment using a scalar label.
                    unmatched.append((i, tag, float(maximum), len(maps)))
                biggest = max(biggest, float(maximum))
                checks[tag] += 1
                checks["new_changed"] += int((np.abs(new - gold) > 1.0e-3).sum())
                checks["new_hits_changed"] += int(((new <= 2) != (gold <= 2)).sum())
                changed[ix] = err.ravel()
                break
            else:
                unmatched.append((i, "none", None, None))
            if (i + 1) % 1000 == 0:
                print(i + 1, dict(checks), len(unmatched), flush=True)
    print(
        "Summary",
        dict(checks),
        "max",
        biggest,
        "different",
        len(unmatched),
        unmatched[:6],
        flush=True,
    )
    if unmatched:
        raise ValueError("Unable to recover all atom maps")
    if limit:
        return
    if not np.array_equal(np.isfinite(changed), np.repeat(~held, np.diff(off))):
        raise ValueError("Leaked atom assignment")
    np.save(out / "errors.npy", changed, allow_pickle=False)
    write(
        out / "manifest.json",
        dict(
            code=sha(__file__),
            inputs=digest(stamp),
            scorer=sha(channel.__file__),
            version=rdBase.rdkitVersion,
            counts=dict(checks),
            largest=biggest,
            archive=sha(out / "errors.npy"),
        ),
    )


def read(folder, d, sizes, proof):
    from . import atomtargets

    m = load(folder / "manifest.json")
    stamp = load(folder / "inputs.json")
    if (
        m["code"] != sha(__file__)
        or m["inputs"] != digest(stamp)
        or stamp["features"] != proof
        or m["largest"] > 1.0e-6
        or m["archive"] != sha(folder / "errors.npy")
        or m["scorer"] != sha(channel.__file__)
        or m["version"] != "2024.09.1"
    ):
        raise ValueError("Changed labels")
    labels = np.load(folder / "errors.npy", allow_pickle=False, mmap_mode="r")
    atomtargets.check(d, labels, sizes)
    return labels, digest(m)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("kit", "base", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--index", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    if a.index:
        index(a.kit, a.base, a.out)
    else:
        audit(a.kit, a.base, a.out, a.limit)
