"""Generate alternative low-strain ring and linker geometries for native search."""
import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign, rdMolDescriptors

from benchmarks.ligand_preparation import _preserves_stereo
from benchmarks.run import read_ccd_block


def add_conformers(path, seed=17, limit=4):
    """Append independent alternative conformers to a prepared query CCD."""
    document = gemmi.cif.read_file(str(path))
    block = document.sole_block()
    original = read_ccd_block(block, path.name)[0]
    heavy = Chem.RemoveHs(original)
    flexible_ring = any(not all(heavy.GetAtomWithIdx(i).GetIsAromatic() for i in ring)
                        for ring in heavy.GetRingInfo().AtomRings() if len(ring) >= 5)
    if not flexible_ring and rdMolDescriptors.CalcNumRotatableBonds(heavy) < 4:
        return 0
    molecule = Chem.AddHs(original, addCoords=True)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    params.pruneRmsThresh = .5
    params.maxIterations = 120
    ids = list(AllChem.EmbedMultipleConfs(molecule, numConfs=10, params=params))
    if not ids:
        return 0
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        results = AllChem.MMFFOptimizeMoleculeConfs(molecule, numThreads=1, maxIters=120)
        energies = [float(energy) for _, energy in results]
    else:
        energies = [0.] * len(ids)
    minimum = min(energies)
    names = [atom.GetProp('ccd_name') for atom in original.GetAtoms()]
    selected = []
    # Retain only chemically valid, low-strain conformations that add diversity.
    atom_map = [(i, i) for i, atom in enumerate(original.GetAtoms()) if atom.GetAtomicNum() > 1]
    for index in np.argsort(energies):
        if energies[index] > minimum + 8:
            continue
        probe = Chem.Mol(molecule, confId=ids[index])
        if not _preserves_stereo(probe):
            continue
        reference = Chem.Mol(original)
        if rdMolAlign.GetAlignmentTransform(probe, reference, atomMap=atom_map)[0] < .45:
            continue
        if any(rdMolAlign.GetAlignmentTransform(probe, prior, atomMap=atom_map)[0] < .5 for prior in selected):
            continue
        selected.append(probe)
        if len(selected) == limit:
            break
    if selected:
        loop = block.init_loop('_docking_conformer.', ('id', 'atom_id', 'x', 'y', 'z'))
        for frame, conformer in enumerate(selected, 1):
            for name, point in zip(names, conformer.GetConformer().GetPositions()):
                loop.add_row([str(frame), name, *(f'{coordinate:.6f}' for coordinate in point)])
        document.write_file(str(path))
    return len(selected)
