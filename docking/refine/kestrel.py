"""Kestrel. Independent query geometries for another pass through the pocket.

The native search can rotate single bonds. Saturated rings and coupled torsions
are harder to explore that way. Embed the isolated query, minimize its energy
and retain shapes that add internal distances absent from the starting set.
No protein or box information is needed to generate the ensemble.
"""

from pathlib import Path
import shutil

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

from benchmarks.ligand_preparation import _preserves_stereo
from benchmarks.run import read_ccd_block
from .weft import force_fields

COLUMNS = ("id", "atom_id", "x", "y", "z")


def metric(mol):
    """Pair distances with extra weight on distances within nonaromatic rings."""
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    i, j = np.triu_indices(len(heavy), 1)
    i, j = np.take(heavy, i), np.take(heavy, j)
    topology = Chem.GetDistanceMatrix(mol)[i, j]
    mask = (topology >= 3) & (topology < 1.0e4)
    i, j = i[mask], j[mask]
    weight = np.ones(len(i))
    for ring in mol.GetRingInfo().AtomRings():
        if len(ring) >= 5 and any(not mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
            nearby = np.flatnonzero(np.min(Chem.GetDistanceMatrix(mol)[list(ring)], axis=0) <= 1)
            weight[np.isin(i, nearby) & np.isin(j, nearby)] += 3.0
    norm = np.sqrt(weight / max(weight.sum(), 1.0))

    def encode(xyz):
        return norm * np.linalg.norm(xyz[i] - xyz[j], axis=1)

    return encode


def conformers(original, *, seed, limit, trials=12):
    """Select a deterministic, diverse subset of low-strain geometries."""
    if not 0 <= limit <= 8 or not 1 <= trials <= 128:
        raise ValueError("Kestrel requires 0–8 shapes and 1–128 trials")
    info = dict(force_field=None, embedded=0, admissible=0, selected=[])
    heavy = Chem.RemoveHs(original)
    count = heavy.GetNumAtoms()
    flexible = rdMolDescriptors.CalcNumRotatableBonds(heavy)
    rings = [
        r
        for r in heavy.GetRingInfo().AtomRings()
        if len(r) >= 5 and any(not heavy.GetAtomWithIdx(i).GetIsAromatic() for i in r)
    ]
    if not limit or not 5 <= count <= 90 or len(Chem.GetMolFrags(heavy)) != 1 or not rings and flexible < 2:
        return [], info
    mol = Chem.AddHs(original, addCoords=True)
    kind, make = force_fields(mol)
    info["force_field"] = kind
    if kind is None:
        return [], info
    encode = metric(original)
    xyz0 = original.GetConformer().GetPositions()
    u, v = np.asarray([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in original.GetBonds()]).T
    bonds = np.linalg.norm(xyz0[u] - xyz0[v], axis=1)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = (int(seed) + 104729) % 2147483647
    parameters.numThreads = 1
    parameters.maxIterations = 40
    parameters.enforceChirality = True
    parameters.useSmallRingTorsions = True
    parameters.pruneRmsThresh = 0.22
    parameters.clearConfs = True
    try:
        ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=trials, params=parameters))
    except (RuntimeError, ValueError):
        return [], info
    info["embedded"] = len(ids)
    candidates = []
    for identifier in ids:
        probe = Chem.Mol(mol, confId=identifier)
        try:
            field = make(probe)
            field.Minimize(maxIts=220)
            energy = float(field.CalcEnergy())
            xyz = probe.GetConformer().GetPositions()[: len(xyz0)].copy()
            if not np.isfinite(energy) or not np.isfinite(xyz).all() or not _preserves_stereo(probe):
                continue
            lengths = np.linalg.norm(xyz[u] - xyz[v], axis=1)
            if (
                np.any(lengths < 0.5)
                or np.any(lengths > 3.0)
                or np.any(np.abs(lengths - bonds) > np.maximum(0.25, 0.18 * bonds))
            ):
                continue
            candidates.append((energy, encode(xyz), xyz))
        except (RuntimeError, ValueError):
            continue
    if not candidates:
        return [], info
    floor = min(c[0] for c in candidates)
    candidates = [item for item in candidates if item[0] <= floor + min(14.0, 6.0 + 0.45 * flexible)]
    info["admissible"] = len(candidates)
    shapes, fingerprints = [], [encode(xyz0)]
    while candidates and len(shapes) < limit:
        # Weigh excess energy against the closest alternative in the ensemble.
        gap = [float(np.min(np.linalg.norm(f - fingerprints, axis=1))) for _, f, _ in candidates]
        merit = [
            np.log1p(d / 0.2) - 0.085 * (c[0] - floor) if d >= 0.11 else -np.inf
            for c, d in zip(candidates, gap, strict=True)
        ]
        best = int(np.argmax(merit))
        if not np.isfinite(merit[best]):
            break
        energy, fingerprint, xyz = candidates.pop(best)
        shapes.append(xyz)
        fingerprints.append(fingerprint)
        info["selected"].append(dict(distance=gap[best], excess=energy - floor))
    return shapes, info


def append(ligand, destination, *, seed=17, limit=4, trials=12):
    """Preserve the full CCD and atom names, including explicit hydrogens."""
    if Path(ligand).resolve() == Path(destination).resolve():
        raise ValueError("A second search needs a separate CCD")
    document = gemmi.cif.read_file(str(ligand))
    block = document.sole_block()
    original = read_ccd_block(block, str(ligand))[0]
    previous = [list(row) for row in block.find("_docking_conformer.", COLUMNS)]
    used = {int(row[0]) for row in previous}
    free = [frame for frame in range(1, 9) if frame not in used]
    shapes, receipt = conformers(original, seed=seed, limit=min(len(free), limit), trials=trials)
    if not shapes:
        shutil.copyfile(ligand, destination)
        return receipt
    loop = block.init_loop("_docking_conformer.", COLUMNS)
    for row in previous:
        loop.add_row(row)
    names = [gemmi.cif.quote(a.GetProp("ccd_name")) for a in original.GetAtoms()]
    for frame, xyz in zip(free, shapes):
        for name, point in zip(names, xyz, strict=True):
            loop.add_row([str(frame), name, *(f"{v:.6f}" for v in point)])
    document.write_file(str(destination))
    return receipt
