"""Deterministically prepare a single independent ligand geometry for docking."""

from hashlib import sha256
import math

import gemmi
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

ORDERS = {
    Chem.BondType.SINGLE: 'SING',
    Chem.BondType.DOUBLE: 'DOUB',
    Chem.BondType.TRIPLE: 'TRIP',
    Chem.BondType.AROMATIC: 'AROM',
}
ATOM_COLUMNS = ('atom_id', 'type_symbol', 'pdbx_model_Cartn_x_ideal',
                'pdbx_model_Cartn_y_ideal', 'pdbx_model_Cartn_z_ideal', 'charge', 'pdbx_aromatic_flag')
BOND_COLUMNS = ('atom_id_1', 'atom_id_2', 'value_order', 'pdbx_aromatic_flag')
STEREO_ERROR = 'Generated coordinates disagree with specified stereochemistry'


def _specified_stereo(molecule):
    return {(site.type, site.centeredOn): (site.descriptor, tuple(site.controllingAtoms))
            for site in Chem.FindPotentialStereo(molecule)
            if site.specified == Chem.StereoSpecified.Specified}


def _preserves_stereo(molecule):
    expected = _specified_stereo(molecule)
    if not expected:
        return True
    realized = Chem.Mol(molecule)
    coordinates = realized.GetConformer()
    for index, point in enumerate(coordinates.GetPositions()):
        coordinates.SetAtomPosition(index, tuple(round(float(axis), 5) for axis in point))
    Chem.RemoveStereochemistry(realized)
    Chem.AssignStereochemistryFrom3D(realized)
    observed = _specified_stereo(realized)
    return all(observed.get(site) == assignment for site, assignment in expected.items())


def write_ccd(molecule, directory, index):
    block_id = f'candidate_{index}'
    document = gemmi.cif.Document()
    block = document.add_new_block(block_id)
    atoms = block.init_loop('_chem_comp_atom.', ATOM_COLUMNS)
    coordinates = molecule.GetConformer()
    names = []
    for i, atom in enumerate(molecule.GetAtoms()):
        element = atom.GetSymbol().upper()
        name = f'{element}{i + 1}'
        names.append(name)
        point = coordinates.GetAtomPosition(i)
        position = (point.x, point.y, point.z)
        if not all(map(math.isfinite, position)):
            raise ValueError('Nonfinite conformer coordinate')
        element = 'D' if element == 'H' and atom.GetIsotope() == 2 else element
        atoms.add_row([name, element, *(f'{p:.5f}' for p in position),
                       str(atom.GetFormalCharge()), 'Y' if atom.GetIsAromatic() else 'N'])
    if molecule.GetNumBonds():
        bonds = block.init_loop('_chem_comp_bond.', BOND_COLUMNS)
        for bond in molecule.GetBonds():
            names_at_ends = names[bond.GetBeginAtomIdx()], names[bond.GetEndAtomIdx()]
            bonds.add_row([*names_at_ends, ORDERS[bond.GetBondType()], 'Y' if bond.GetIsAromatic() else 'N'])
    path = directory / f'{block_id}.cif'
    document.write_file(str(path))
    return path


def _embed(smiles, embedding_iterations=None):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1 or molecule.GetNumHeavyAtoms() < 2:
        raise ValueError('Expected a connected, parseable molecule with two or more heavy atoms')
    if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
        raise ValueError('The ligand contains a radical')
    if any(bond.GetBondType() not in ORDERS for bond in molecule.GetBonds()):
        raise ValueError('The ligand contains an unsupported bond type')
    canonical = Chem.MolToSmiles(molecule, isomericSmiles=True)
    molecule = Chem.AddHs(molecule)
    etkdg = AllChem.ETKDGv3()
    etkdg.randomSeed = max(int.from_bytes(sha256(canonical.encode()).digest()[:4], 'big') & 0x7fffffff, 1)
    etkdg.numThreads = 1
    etkdg.enforceChirality = True
    if embedding_iterations is not None:
        etkdg.maxIterations = embedding_iterations
    embedded = False
    for random_coordinates in (False, True):
        etkdg.useRandomCoords = random_coordinates
        if AllChem.EmbedMolecule(molecule, etkdg) >= 0:
            embedded = True
            if _preserves_stereo(molecule):
                return molecule
    raise ValueError(STEREO_ERROR if embedded else 'ETKDG failed to generate a conformer')


def _relax(molecule):
    # Keep the original embedding intact if the optimizer cannot produce a usable geometry.
    relaxed = Chem.Mol(molecule)
    status = -1
    try:
        if AllChem.MMFFHasAllMoleculeParams(relaxed):
            status = AllChem.MMFFOptimizeMolecule(relaxed, maxIters=150)
        elif AllChem.UFFHasAllMoleculeParams(relaxed):
            status = AllChem.UFFOptimizeMolecule(relaxed, maxIters=150)
    except (RuntimeError, ValueError):
        pass
    if (status >= 0 and all(math.isfinite(p) for atom in relaxed.GetConformer().GetPositions() for p in atom)
            and _preserves_stereo(relaxed)):
        return relaxed
    return molecule


def prepare(task, *, embed_only=False, embedding_iterations=None):
    index, smiles, directory = task
    try:
        molecule = _embed(smiles, embedding_iterations)
        if not embed_only:
            molecule = _relax(molecule)
        return write_ccd(molecule, directory, index), None
    except (RuntimeError, ValueError) as error:
        return None, str(error)


def prepare_checkpoint(task, embedding_iterations=None):
    """Write the embedded CCD and retain full precision for later relaxation."""
    index, smiles, directory = task
    try:
        molecule = _embed(smiles, embedding_iterations)
        flags = Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
        packed = molecule.ToBinary(flags)
        return write_ccd(molecule, directory, index), packed, None
    except (RuntimeError, ValueError) as error:
        return None, None, str(error)


def relax_checkpoint(task):
    """Relax an in-memory RDKit checkpoint without repeating the embedding."""
    index, packed, directory = task
    if not isinstance(packed, bytes) or not packed:
        return None, 'Expected an embedded ligand checkpoint'
    try:
        molecule = Chem.Mol(packed)
        if not _preserves_stereo(molecule):
            raise ValueError(STEREO_ERROR)
        molecule = _relax(molecule)
        return write_ccd(molecule, directory, index), None
    except (RuntimeError, ValueError) as error:
        return None, str(error)


def quiet_warnings():
    RDLogger.DisableLog('rdApp.warning')
