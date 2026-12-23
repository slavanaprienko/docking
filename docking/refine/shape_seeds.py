"""Place independent ligand conformers against a site atom cloud."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import rosette


def cloud_molecule(points, elements):
    """Create an unbonded shape reference from only permitted site information."""
    builder = Chem.RWMol()
    for element in elements:
        atom = Chem.Atom(int(element))
        atom.SetNoImplicit(True)
        builder.AddAtom(atom)
    cloud = builder.GetMol()
    cloud.UpdatePropertyCache(strict=False)
    conformer = Chem.Conformer(len(points))
    conformer.Set3D(True)
    for index, point in enumerate(points):
        conformer.SetAtomPosition(index, point)
    cloud.AddConformer(conformer)
    return cloud


def independent_conformers(query, count):
    hydrogens = Chem.AddHs(query, addCoords=True)
    parameters = AllChem.ETKDGv3()
    parameters.randomSeed = 17
    parameters.numThreads = 1
    parameters.pruneRmsThresh = .4
    parameters.maxIterations = 120
    embedded = list(AllChem.EmbedMultipleConfs(hydrogens, numConfs=count, params=parameters))
    if embedded and AllChem.MMFFHasAllMoleculeParams(hydrogens):
        AllChem.MMFFOptimizeMoleculeConfs(hydrogens, numThreads=1, maxIters=80)
    heavy = Chem.RemoveHs(hydrogens)
    return [Chem.Mol(query)] + [Chem.Mol(heavy, confId=conf.GetId()) for conf in heavy.GetConformers()]


def align(query, points, elements, receptor_xyz, *, conformers=10, maximum=6):
    """Use shape alignment and element-aware rigid optimization to seed search."""
    from rdkit.Chem import rdShapeAlign

    points = np.asarray(points, dtype=float)
    elements = np.asarray(elements, dtype=int)
    z = np.array([atom.GetAtomicNum() for atom in query.GetAtoms()])
    tree = cKDTree(receptor_xyz)
    reference = rdShapeAlign.PrepareConformer(cloud_molecule(points, elements), useColors=False)
    attempts = []

    def score(xyz):
        nearest = tree.query(xyz)[0]
        clash = np.square(np.maximum(0., 2.65 - nearest)).mean()
        packing = np.exp(-.5 * np.square((nearest - 3.3) / 1.2)).mean()
        shape = rosette.score(xyz[None], z, points, elements)[0]
        return float(shape - 1.6 * clash + .06 * packing)

    for probe in independent_conformers(query, conformers):
        try:
            rdShapeAlign.AlignMol(reference, probe, useColors=False)
        except RuntimeError:
            continue
        xyz = probe.GetConformer().GetPositions()
        origin = xyz.mean(0)
        centered = xyz - origin
        initial_score = score(xyz)
        attempts.append((initial_score, xyz))

        def moved(params):
            return Rotation.from_rotvec(params[:3]).apply(centered) + origin + params[3:]

        result = minimize(lambda p: -score(moved(p)), np.zeros(6), method="L-BFGS-B",
                          bounds=[(-.55, .55)] * 3 + [(-1.8, 1.8)] * 3,
                          options={"maxiter": 18, "ftol": 1.e-7})
        if np.isfinite(result.fun) and -result.fun > initial_score:
            attempts.append((-float(result.fun), moved(result.x)))
    chosen = []
    for _, xyz in sorted(attempts, key=lambda item: -item[0]):
        if any(np.sqrt(np.square(xyz - other).sum(1).mean()) < .6 for other in chosen):
            continue
        chosen.append(xyz)
        if len(chosen) == maximum:
            break
    return chosen
