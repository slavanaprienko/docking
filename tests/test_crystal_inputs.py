"""Verify residue identity, alternate sites and ligand chemistry with synthetic inputs."""

from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.ligand_preparation import write_ccd
from benchmarks.run import ATOM_FIELDS
from fixed_dock import ligand_states, receptor, templates
from fixed_dock.residue_contacts import ContactReceptor


def site(atom, *, element="C", residue="ALA", chain="A", seq="1", entity="1",
         coords=(0., 0., 0.), alt=".", occupancy="1", pdb="ATOM"):
    return [pdb, element, atom, residue, chain, entity, seq, alt, *map(str, coords), occupancy,
            "1", chain, seq, "?"]


def write_atoms(path, records, omit=()):
    document = gemmi.cif.Document()
    block = document.add_new_block("synth")
    polymers = block.init_loop("_entity_poly.", ("entity_id", "type"))
    polymers.add_row(("1", "'polypeptide(L)'"))
    columns = [name for name in ATOM_FIELDS if name not in omit]
    atoms = block.init_loop("_atom_site.", columns)
    for record in records:
        atoms.add_row([p for k, p in zip(ATOM_FIELDS, record, strict=True) if k in columns])
    document.write_file(str(path))


class ScientificRegression(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "fixture.cif"

    def test_standard_uncertainty_notation_for_receptor_occupancy_and_coordinates(self):
        write_atoms(self.path, [site("CA", coords=("1.00(1)", 0, 0), occupancy="0.80(1)")])
        identity, names, coordinates = templates.trace(self.path, "A")
        self.assertEqual((identity, names), ("A", ("ALA",)))
        np.testing.assert_array_equal(coordinates, [[1., 0., 0.]])

    def test_missing_label_sequence_uses_distinct_author_residues(self):
        records = [site("CA", seq="?"), site("CA", seq="?", residue="GLY", coords=(3.8, 0., 0.))]
        records[0][14] = "12"
        records[1][14] = "13"
        write_atoms(self.path, records)
        observed = receptor.receptor_sites(self.path, "A")
        self.assertEqual([res.auth_seq for res, _ in observed], ["12", "13"])
        self.assertEqual(templates.trace(self.path, "A")[1], ("ALA", "GLY"))
        self.assertEqual(templates.pocket_center(self.path, "A", None, None, ["13"]), [3.8, 0., 0.])

    def test_alternate_site_tie_matches_native_float32_sum(self):
        records = [site("N", element="N"), site("CA", alt="A", occupancy="0.30", coords=(1., 0., 0.)),
                   site("CA", alt="B", occupancy="0.10", coords=(2., 0., 0.)),
                   site("C", alt="B", occupancy="0.20")]
        write_atoms(self.path, records)
        self.assertEqual(np.float32(.1) + np.float32(.2), np.float32(.3))
        self.assertEqual([(s[2], s[7]) for _, s in receptor.receptor_sites(self.path, "A")],
                         [("N", ""), ("CA", "A")])

    def test_receptor_metal_chain_and_first_model_selection_remain_native_compatible(self):
        protein = [site("CA"), site("CA", chain="B")]
        zinc = site("ZN", element="ZN", residue="ZN", chain="M", entity="2", seq=".", pdb="HETATM")
        zinc[13:15] = ["A", "14"]
        magnesium = site("MG", element="MG", residue="MG", chain="N", entity="3", seq=".", pdb="HETATM")
        magnesium[13:15] = ["B", "17"]
        other_model = zinc.copy()
        other_model[12] = "2"
        other_model[8] = "10"
        write_atoms(self.path, [*protein, zinc, magnesium, other_model])
        self.assertEqual([(res.label_chain, res.kind, s[8]) for res, s in receptor.receptor_sites(self.path, "A")],
                         [("A", "protein", "0.0"), ("M", "metal", "0.0")])

    def test_trace_orders_residues_and_keeps_modified_polymer_ca(self):
        records = [site("CA", seq="3", coords=(3., 0., 0.)),
                   site("CA", residue="MSE", seq="2", coords=(2., 0., 0.), pdb="HETATM"),
                   site("CA", residue="GLY", seq="1", coords=(1., 0., 0.))]
        write_atoms(self.path, records)
        _, names, xy = templates.trace(self.path, "A")
        self.assertEqual(names, ("GLY", "MSE", "ALA"))
        np.testing.assert_array_equal(xy[:, 0], [1., 2., 3.])
        self.assertEqual(templates.pocket_center(self.path, "A", None, None, ["2"]), [2., 0., 0.])

    def test_matching_keeps_deposited_sequence_and_selected_chemistry_separate(self):
        records = [site("CA", residue="THR", seq="1", alt="A", occupancy=".5"),
                   site("CA", residue="TPO", seq="1", alt="B", occupancy=".5", pdb="HETATM"),
                   site("P", element="P", residue="TPO", seq="1", alt="B", occupancy=".25",
                        coords=(2., 0., 0.), pdb="HETATM"),
                   site("CA", residue="MSE", seq="2", coords=(4., 0., 0.), pdb="HETATM"),
                   site("CA", residue="ALA", seq="3", coords=(8., 0., 0.))]
        write_atoms(self.path, records)
        self.assertEqual(templates.trace(self.path, "A")[1], ("TPO", "MSE", "ALA"))
        protein = ContactReceptor.read(self.path, "A")
        self.assertEqual(protein.sequence, ("THR", "ALA"))
        self.assertEqual([r.residue for r in protein.residues], ["TPO", "ALA"])
        np.testing.assert_array_equal(protein.residue_index, [0, 0, 1])

    def test_center_follows_a_single_deposited_alternate(self):
        records = [site("CA")]
        for name, x, weights in (("C1", 0., (.6, .4)), ("C2", 1., (.4, .6))):
            for i, alt in enumerate("AB"):
                records.append(site(name, residue="LIG", chain="B", seq="2", entity="2", pdb="HETATM",
                                    alt=alt, occupancy=str(weights[i]), coords=(x + 5 * i, 0., 0.)))
        write_atoms(self.path, records)
        self.assertEqual(templates.pocket_center(self.path, None, None, "B", None), [.5, 0., 0.])

    def simple_component(self, smiles="CCO"):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        if AllChem.EmbedMolecule(mol, randomSeed=17) != 0:
            raise RuntimeError("Fixture embedding failed")
        path = write_ccd(mol, self.path.parent, 1)
        doc = gemmi.cif.read_file(str(path))
        doc.sole_block().set_pair("_chem_comp.id", "LIG")
        doc.write_file(str(path))
        return mol, path

    def write_component_sites(self, mol, coords, omit=()):
        records = [site("CA")]
        for i, (atom, xyz) in enumerate(zip(mol.GetAtoms(), coords, strict=True), 1):
            if atom.GetAtomicNum() != 1:
                symbol = atom.GetSymbol().upper()
                records.append(site(f"{symbol}{i}", element=symbol, residue="LIG", chain="B", seq="2",
                                    entity="2", coords=xyz, pdb="HETATM"))
        write_atoms(self.path, records, omit=omit)

    def test_deposited_ligand_allows_omitted_insertion_column(self):
        mol, component = self.simple_component()
        xyz = mol.GetConformer().GetPositions()
        self.write_component_sites(mol, xyz, omit={"pdbx_PDB_ins_code"})
        matched, coordinates, component_name = templates.deposited_ligand(self.path, "B", component)
        self.assertEqual((matched.GetNumAtoms(), component_name), (3, "LIG"))
        np.testing.assert_array_equal(coordinates, xyz[:3])

    def test_opposite_deposited_stereochemistry_is_rejected(self):
        mol, component = self.simple_component("C[C@H](O)CC")
        xyz = mol.GetConformer().GetPositions().copy()
        xyz[:, 0] *= -1
        self.write_component_sites(mol, xyz)
        with self.assertRaisesRegex(ValueError, "stereo"):
            templates.deposited_ligand(self.path, "B", component)

    def test_invalid_sibling_state_does_not_remove_input_or_valid_sibling(self):
        mol, _ = self.simple_component("CC(=O)O")
        parent = ligand_states.heavy(mol)

        def protonate(_input, **_kwargs):
            return ["[CH3:1][C:2](=[O:3])[O-:4]", "invalid-smiles"]

        states, warnings, errors = ligand_states.enumerate_parent(parent, 1, self.path.parent, 7.0, 8,
                                                                 {"dimorphite": protonate})
        self.assertEqual([item["charge"] for item in states], [0, -1])
        self.assertEqual(warnings, 0)
        self.assertEqual(len(errors), 1)

    def test_relative_stereochemistry_is_not_replaced_with_one_absolute_isomer(self):
        ligand = Chem.MolFromSmiles("C[C@H](O)[C@H](C)F |&1:1,3|")
        self.assertEqual(len(ligand.GetStereoGroups()), 1)
        with self.assertRaisesRegex(ValueError, "relative or mixture stereochemistry"):
            ligand_states.heavy(ligand)

    def test_relative_stereochemistry_in_smiles_library_is_detected(self):
        source = self.path.with_suffix(".smi")
        source.write_text("C[C@H](O)[C@H](C)F |&1:1,3| relative-sample\n")
        out = self.path.parent / "states"
        options = Namespace(ligand=[source], smiles=[], ph=7., max_variants=8,
                            out_dir=out, regenerate_3d=False)
        with mock.patch.object(ligand_states, "providers_for", return_value=({}, {})):
            self.assertEqual(ligand_states.run(options), 1)
        report = json.loads((out / "summary.json").read_text())
        self.assertEqual((report["parents"], report["states"]), (1, 0))
        self.assertIn("relative or mixture stereochemistry", (out / "parents.tsv").read_text())
