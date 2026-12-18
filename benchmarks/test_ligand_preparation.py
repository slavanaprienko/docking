import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem

from ligand_preparation import STEREO_ERROR, _embed, _preserves_stereo, _relax, prepare, relax_checkpoint
from rank_template import query_component
from run import read_ccd


def reflect(molecule):
    conformer = molecule.GetConformer()
    for index, point in enumerate(conformer.GetPositions()):
        x, y, z = map(float, point)
        conformer.SetAtomPosition(index, (-x, y, z))


class LigandStereochemistryTests(unittest.TestCase):
    def test_deuterium_survives_ccd_roundtrip(self):
        smiles = 'C[C@H]([2H])F'
        with tempfile.TemporaryDirectory() as directory:
            path, error = prepare((1, smiles, Path(directory)))
            self.assertIsNone(error)
            molecule, by_name = read_ccd(path)
            deuterium, = [atom for atom in molecule.GetAtoms() if atom.GetIsotope() == 2]
            self.assertEqual(deuterium.GetAtomicNum(), 1)
            self.assertEqual(by_name[deuterium.GetProp('ccd_name')], deuterium.GetIdx())
            self.assertEqual(Chem.MolToInchiKey(molecule), Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)))

    def test_deuterium_is_excluded_from_template_heavy_atom_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path, error = prepare((1, '[2H]OC[C@H](F)Cl', Path(directory)))
            self.assertIsNone(error)
            _, heavy, key = query_component(path)
            self.assertEqual(heavy.GetNumAtoms(), 5)
            self.assertEqual(key, Chem.MolToInchiKey(Chem.MolFromSmiles('OC[C@H](F)Cl'))[:14])

    def test_input_assignment_is_checked_against_coordinates(self):
        molecule = _embed('C[C@H](O)F')
        self.assertTrue(_preserves_stereo(molecule))
        reflect(molecule)
        self.assertFalse(_preserves_stereo(molecule))
        Chem.RemoveStereochemistry(molecule)
        self.assertTrue(_preserves_stereo(molecule))

    def test_embedding_retries_invalid_coordinates(self):
        initial = _embed('C[C@H](O)F')
        starts = []

        def embed(molecule, settings):
            starts.append(settings.useRandomCoords)
            molecule.RemoveAllConformers()
            molecule.AddConformer(Chem.Conformer(initial.GetConformer()))
            if not settings.useRandomCoords:
                reflect(molecule)
            return 0

        with patch('ligand_preparation.AllChem.EmbedMolecule', side_effect=embed):
            geometry = _embed('C[C@H](O)F')
        self.assertEqual(starts, [False, True])
        self.assertTrue(_preserves_stereo(geometry))

    def test_relaxation_keeps_valid_input_if_stereochemistry_flips(self):
        molecule = _embed('C[C@H](O)F')

        def inverted(candidate, **_):
            reflect(candidate)
            return 0

        with patch('ligand_preparation.AllChem.MMFFOptimizeMolecule', side_effect=inverted):
            self.assertIs(_relax(molecule), molecule)
        self.assertTrue(_preserves_stereo(molecule))

    def test_bad_checkpoint_cannot_be_exported(self):
        molecule = _embed('C[C@H](O)F')
        reflect(molecule)
        with tempfile.TemporaryDirectory() as directory:
            path, error = relax_checkpoint((1, molecule.ToBinary(), Path(directory)))
            self.assertIsNone(path)
            self.assertEqual(error, STEREO_ERROR)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_assigned_double_bond_geometry_is_checked(self):
        e_isomer = _embed('C/C=C/C')
        z_isomer = _embed('C/C=C\\C')
        self.assertTrue(_preserves_stereo(e_isomer))
        self.assertTrue(_preserves_stereo(z_isomer))
        e_isomer.RemoveAllConformers()
        e_isomer.AddConformer(Chem.Conformer(z_isomer.GetConformer()))
        self.assertFalse(_preserves_stereo(e_isomer))


if __name__ == '__main__':
    unittest.main()
