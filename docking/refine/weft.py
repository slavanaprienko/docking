"""Generate independent query conformers conditioned on a permitted site scaffold."""

from pathlib import Path
import shutil

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from benchmarks.ligand_preparation import _preserves_stereo
from benchmarks.run import read_ccd_block
from docking.inputs import heavy_graph
from . import grapnel, rosette


def aligned(xyz, indices, target):
    """Proper rigid fit of mapped atoms, applied to every ligand atom."""
    source = xyz[indices]
    origin, destination = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - origin).T @ (target - destination))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return (xyz - origin) @ u @ vt + destination


def rmsd(first, second):
    return float(np.sqrt(np.square(first - second).sum(1).mean()))


def force_fields(molecule):
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        properties = AllChem.MMFFGetMoleculeProperties(molecule, mmffVariant="MMFF94s")
        return "MMFF94s", lambda probe: AllChem.MMFFGetMoleculeForceField(probe, properties)
    if AllChem.UFFHasAllMoleculeParams(molecule):
        return "UFF", AllChem.UFFGetMoleculeForceField
    return None, None


def restrained(probe, indices, target, make_field, force_field):
    conf = probe.GetConformer()
    xyz = aligned(conf.GetPositions(), indices, target)
    for i, point in enumerate(xyz):
        conf.SetAtomPosition(i, point)
    field = make_field(probe)
    constrain = field.UFFAddDistanceConstraint if force_field == "UFF" else field.MMFFAddDistanceConstraint
    for index, position in zip(indices, target, strict=True):
        point = field.AddExtraPoint(*map(float, position), fixed=True) - 1
        constrain(point, int(index), False, 0., .25, 35.)
    field.Initialize()
    field.Minimize(maxIts=160)
    return float(make_field(probe).CalcEnergy())


def embed(molecule, indices, target, seed, count, *, random_coordinates=False):
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = seed
    parameters.numThreads = 1
    parameters.pruneRmsThresh = .35
    parameters.maxIterations = 60
    parameters.enforceChirality = True
    parameters.useRandomCoords = random_coordinates
    parameters.SetCoordMap({int(i): Point3D(*map(float, xyz)) for i, xyz in zip(indices, target, strict=True)})
    return list(AllChem.EmbedMultipleConfs(molecule, numConfs=count, params=parameters))


def candidates(original, mappings, points, elements, *, seed=17, limit=4):
    receipt = dict(mappings=len(mappings), mapped_atoms=max((len(mapping) for _, mapping in mappings), default=0),
                   force_field=None, attempted_mappings=0, embedded=0, admissible=0, selected=[])
    if not mappings or not limit:
        return [], receipt
    molecule = Chem.AddHs(original, addCoords=True)
    names = {atom.GetProp("ccd_name"): atom.GetIdx() for atom in original.GetAtoms()}
    heavy = np.array([atom.GetIdx() for atom in original.GetAtoms() if atom.GetAtomicNum() > 1])
    query_elements = np.array([original.GetAtomWithIdx(int(i)).GetAtomicNum() for i in heavy])
    original_xyz = original.GetConformer().GetPositions()
    bonds = np.array([(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in original.GetBonds()],
                     dtype=int).reshape(-1, 2)
    original_lengths = np.linalg.norm(original_xyz[bonds[:, 0]] - original_xyz[bonds[:, 1]], axis=1)
    kind, make_field = force_fields(molecule)
    receipt["force_field"] = kind
    if kind is None:
        return [], receipt

    # Compare restrained conformers with a relaxed independent query using the
    # same unrestrained force field. The original CCD geometry stays intact.
    reference = Chem.Mol(molecule)
    field = make_field(reference)
    field.Minimize(maxIts=160)
    baseline = float(field.CalcEnergy())
    if not np.isfinite(baseline):
        return [], receipt
    receipt["independent_energy"] = baseline
    proposals = []
    for j, (_, mapping) in enumerate(mappings[:6]):
        indices = np.array([names[name] for name, _ in mapping])
        target = np.asarray([position for _, position in mapping], dtype=float)
        if len(indices) < 6 or len(set(indices)) != len(indices) or not np.isfinite(target).all():
            continue
        receipt["attempted_mappings"] += 1
        probe_set = Chem.Mol(molecule)
        try:
            ids = embed(probe_set, indices, target, seed + 31 * j, 3)
            if not ids:
                ids = embed(probe_set, indices, target, seed + 31 * j + 1, 2, random_coordinates=True)
        except (RuntimeError, ValueError):
            continue
        receipt["embedded"] += len(ids)
        for identifier in ids:
            probe = Chem.Mol(probe_set, confId=identifier)
            try:
                energy = restrained(probe, indices, target, make_field, kind)
                xyz = probe.GetConformer().GetPositions()[:original.GetNumAtoms()]
                if not np.isfinite(energy) or not np.isfinite(xyz).all() or not _preserves_stereo(probe):
                    continue
                lengths = np.linalg.norm(xyz[bonds[:, 0]] - xyz[bonds[:, 1]], axis=1)
                if (np.any(lengths < .5) or np.any(lengths > 3.)
                        or np.any(np.abs(lengths - original_lengths) > np.maximum(.25, .18 * original_lengths))):
                    continue
                fit = rmsd(xyz[indices], target)
                if fit > 1.:
                    continue
                shape = float(rosette.score(xyz[heavy][None], query_elements, points, elements)[0])
                if not np.isfinite(shape):
                    continue
                proposals.append((xyz.copy(), dict(mapping=j + 1, mapped_atoms=len(indices), target_rmsd_A=fit,
                                                  energy=energy, site_score=shape)))
            except (RuntimeError, ValueError, np.linalg.LinAlgError):
                continue
    receipt["admissible"] = len(proposals)
    if not proposals:
        return [], receipt

    minimum = min(baseline, min(info["energy"] for _, info in proposals))
    strain_limit = max(12., .45 * len(heavy))
    # Favor the site-conditioned shape and larger matched subgraphs among
    # conformers with comparable strain. Rigidly equivalent shapes have no
    # value as alternate frames in native search.
    def merit(item):
        _, info = item
        return ((info["energy"] - minimum) / strain_limit + .8 * info["target_rmsd_A"]
                - 1.5 * info["site_score"] - .5 * info["mapped_atoms"] / len(heavy))

    selected = []
    for xyz, info in sorted(proposals, key=merit):
        if info["energy"] > minimum + strain_limit:
            continue
        if rmsd(aligned(xyz, heavy, original_xyz[heavy])[heavy], original_xyz[heavy]) < .55:
            continue
        if any(rmsd(aligned(xyz, heavy, previous[heavy])[heavy], previous[heavy]) < .65 for previous in selected):
            continue
        selected.append(xyz)
        receipt["selected"].append(info)
        if len(selected) == limit:
            break
    return selected, receipt


def add_conformers(ligand, destination, points, elements, *, seed=17, limit=4, mapping_builder=None):
    """Write a query CCD copy with complete conditioned alternate frames."""
    ligand, destination = Path(ligand), Path(destination)
    if ligand.resolve() == destination.resolve():
        raise ValueError("Weft requires a separate query CCD destination")
    if not 0 <= limit <= 4:
        raise ValueError("Weft supports up to four new conformers")
    points, elements = np.asarray(points, dtype=float), np.asarray(elements, dtype=int)
    if points.shape != (len(elements), 3) or not np.isfinite(points).all() or not len(points):
        raise ValueError("Invalid site marker")

    document = gemmi.cif.read_file(str(ligand))
    block = document.sole_block()
    original = read_ccd_block(block, str(ligand))[0]
    query = heavy_graph(original)
    names = tuple(atom.GetProp("ccd_name") for atom in query.GetAtoms())
    mappings = (mapping_builder or grapnel.mappings)(query, names, points, elements)
    columns = ("id", "atom_id", "x", "y", "z")
    previous = [list(row) for row in block.find("_docking_conformer.", columns)]
    used = {int(row[0]) for row in previous}
    available = [frame for frame in range(1, 9) if frame not in used]
    selected, receipt = candidates(original, mappings, points, elements, seed=seed,
                                   limit=min(limit, len(available)))
    if not selected:
        shutil.copyfile(ligand, destination)
        return receipt
    all_names = [atom.GetProp("ccd_name") for atom in original.GetAtoms()]
    loop = block.init_loop("_docking_conformer.", columns)
    for row in previous:
        loop.add_row(row)
    for frame, xyz in zip(available, selected):
        for name, point in zip(all_names, xyz, strict=True):
            loop.add_row([str(frame), gemmi.cif.quote(name), *(f"{coordinate:.6f}" for coordinate in point)])
    document.write_file(str(destination))
    return receipt
