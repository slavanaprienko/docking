"""Repair severe local contacts while preserving a predicted ligand pose."""

import numpy as np
from dataclasses import replace
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


def ligand_radii(molecule):
    periodic = Chem.GetPeriodicTable()
    return np.array([periodic.GetRvdw(atom.GetAtomicNum()) for atom in molecule.GetAtoms()])


def local_contacts(receptor, xyz, radii):
    indices = np.unique(np.concatenate([np.asarray(ids, dtype=int) for ids in receptor.tree.query_ball_point(xyz, 6.)]))
    indices = indices[~receptor.metal[indices]]
    return receptor.xyz[indices], radii[:, None] + receptor.radius[indices][None, :]


def overlap(xyz, protein, sums, fraction):
    distances = np.linalg.norm(xyz[:, None] - protein[None], axis=-1)
    return np.maximum(0., fraction * sums - distances)


def rigid_repair(molecule, receptor):
    xyz = molecule.GetConformer().GetPositions()
    radii = ligand_radii(molecule)
    protein, sums = local_contacts(receptor, xyz, radii)
    if not len(protein):
        return xyz, False
    initial = overlap(xyz, protein, sums, .75)
    if initial.max() < .005:
        return xyz, False
    center = xyz.mean(0)
    centered = xyz - center

    def transform(parameters):
        return Rotation.from_rotvec(parameters[:3]).apply(centered) + center + parameters[3:]

    def objective(parameters):
        points = transform(parameters)
        severe = overlap(points, protein, sums, .78)
        movement = np.square(points - xyz).sum(1).mean()
        return 20. * np.square(severe).sum() + .4 * movement

    fitted = minimize(objective, np.zeros(6), method="L-BFGS-B",
                      bounds=[(-.18, .18)] * 3 + [(-.65, .65)] * 3,
                      options={"maxiter": 30, "ftol": 1.e-8})
    if not np.isfinite(fitted.fun):
        return xyz, False
    moved = transform(fitted.x)
    if np.sqrt(np.square(moved - xyz).sum(1).mean()) > .75:
        return xyz, False
    remaining = overlap(moved, protein, sums, .75)
    if np.square(remaining).sum() >= .5 * np.square(initial).sum():
        return xyz, False
    return moved, True


def with_coordinates(molecule, xyz):
    result = Chem.Mol(molecule)
    for index, point in enumerate(xyz):
        result.GetConformer().SetAtomPosition(index, point)
    return result


def uff_energy(molecule):
    hydrogenated = Chem.AddHs(molecule, addCoords=True)
    if not AllChem.UFFHasAllMoleculeParams(hydrogenated):
        return None
    value = AllChem.UFFGetMoleculeForceField(hydrogenated).CalcEnergy()
    return float(value) if np.isfinite(value) else None


def strain_repair(molecule, reference, receptor):
    """Constrain internal minimization to the docked heavy-atom neighborhood."""
    initial = uff_energy(molecule)
    baseline = uff_energy(reference)
    if initial is None or baseline is None or initial < max(5. * baseline, baseline + 10. * molecule.GetNumAtoms()):
        return molecule, False
    hydrogenated = Chem.AddHs(molecule, addCoords=True)
    field = AllChem.UFFGetMoleculeForceField(hydrogenated)
    for index in range(molecule.GetNumAtoms()):
        field.UFFAddPositionConstraint(index, .15, 60.)
    field.Initialize()
    field.Minimize(maxIts=100)
    adjusted = Chem.RemoveHs(hydrogenated)
    old, new = molecule.GetConformer().GetPositions(), adjusted.GetConformer().GetPositions()
    if np.sqrt(np.square(new - old).sum(1).mean()) > .45:
        return molecule, False
    Chem.AssignStereochemistryFrom3D(adjusted, replaceExistingTags=True)
    if Chem.MolToSmiles(adjusted, isomericSmiles=True) != Chem.MolToSmiles(molecule, isomericSmiles=True):
        return molecule, False
    energy = uff_energy(adjusted)
    protein, sums = local_contacts(receptor, old, ligand_radii(molecule))
    before = np.square(overlap(old, protein, sums, .75)).sum()
    after = np.square(overlap(new, protein, sums, .75)).sum()
    if energy is None or energy > .7 * initial or after > before + .0025:
        return molecule, False
    return adjusted, True


def repair(molecule, reference, receptor):
    """Return the rigid and strain-corrected poses and their movement receipts."""
    xyz, moved = rigid_repair(molecule, receptor)
    rigid = with_coordinates(molecule, xyz)
    adjusted, strain = strain_repair(rigid, reference, receptor)
    second_move = False
    if strain:
        xyz, second_move = rigid_repair(adjusted, receptor)
        adjusted = with_coordinates(adjusted, xyz)
    return rigid, adjusted, dict(rigid=moved, strain=strain, second_move=second_move)


def refine_result(receptor_path, graph, result, chain=None):
    """Apply the bounded correction to the ranked poses of a docking result."""
    from benchmarks.run import place
    from ._prepared import prepared
    from .choice._site_inputs import Receptor

    receptor = prepared(Receptor.from_cif, Path(receptor_path), chain)
    corrected = result.xyz.copy()
    receipts = []
    for index, coords in enumerate(result.xyz):
        # Keep the same coordinate precision used in the reported SDF poses.
        molecule = Chem.MolFromMolBlock(Chem.MolToMolBlock(place(graph, coords)))
        if molecule is None:
            receipts.append(dict(error="Could not read the prepared pose"))
            continue
        try:
            _, adjusted, details = repair(molecule, graph, receptor)
            if details["rigid"] or details["strain"] or details["second_move"]:
                corrected[index] = adjusted.GetConformer().GetPositions()
        except (ValueError, RuntimeError) as error:
            details = dict(error=repr(error))
        receipts.append(details)
    displacement = np.sqrt(np.square(corrected - result.input_xyz).sum(2).mean(1))
    diagnostics = dict(result.diagnostics, fender=receipts,
                       displacement_before_fender_A=result.diagnostics["displacement_A"],
                       displacement_A=displacement.tolist())
    return replace(result, xyz=corrected, diagnostics=diagnostics)
