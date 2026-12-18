"""Tests for the standalone reference tetrahedral preflight."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gemmi
import numpy as np
from rdkit import Chem

if __package__:
    from . import reference_stereo as audit
else:
    import reference_stereo as audit

from run import place, read_ccd

HERE = Path(__file__).resolve().parent
STRUCTURE = HERE / "structures/3MXF.cif"
CCD = HERE / "components/JQ1.cif"
TETRAHEDRON = np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)


def named(smiles, points):
    molecule = Chem.MolFromSmiles(smiles)
    for i, atom in enumerate(molecule.GetAtoms()):
        atom.SetProp("ccd_name", f"{atom.GetSymbol()}_{i}")
    return place(molecule, np.asarray(points, dtype=float))


class ReferenceStereoTests(unittest.TestCase):
    def setUp(self):
        self.reference = named("C(F)(Cl)(Br)I", TETRAHEDRON)

    def test_bundled_brd4_reference(self):
        report = audit.inspect(STRUCTURE, CCD, "B")
        copies = list(report["references"].values())
        self.assertEqual(report["component"], "JQ1")
        self.assertGreater(len(copies), 0)
        self.assertEqual(copies[0]["ideal"]["status"], "agreement")
        self.assertEqual(copies[0]["ideal"]["centers"][0]["query_atom"], "CBC")

    def test_opposite_and_rigid_frame_preserves_sign(self):
        mirror = TETRAHEDRON * [-1, 1, 1]
        opposite = audit.compare_stereo(self.reference, named("C(F)(Cl)(Br)I", mirror))
        self.assertEqual(opposite["status"], "opposite")
        self.assertEqual(opposite["centers"][0]["query_atom"], "C_0")
        theta = .34
        c, s = np.cos(theta), np.sin(theta)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        moved = named("C(F)(Cl)(Br)I", TETRAHEDRON @ rotation + [2., 3., 4.])
        self.assertEqual(audit.compare_stereo(self.reference, moved)["status"], "agreement")

    def test_atom_order_renaming_and_cip_metadata(self):
        permuted = Chem.RenumberAtoms(self.reference, [4, 2, 0, 1, 3])
        permuted.GetAtomWithIdx(2).SetProp("_CIPCode", "S")
        self.assertEqual(audit.compare_stereo(self.reference, permuted)["status"], "agreement")
        for i, atom in enumerate(permuted.GetAtoms()):
            atom.SetProp("ccd_name", f"new_{i}")
        renamed = audit.compare_stereo(self.reference, permuted)
        self.assertEqual(renamed["status"], "agreement")
        self.assertEqual(renamed["mapping_basis"], "heavy_graph")

    def test_planar_ambiguous_and_missing_or_invalid_coordinates(self):
        planar = TETRAHEDRON * [1, 1, 0]
        comparison = audit.compare_stereo(self.reference, named("C(F)(Cl)(Br)I", planar))
        self.assertEqual(comparison["status"], "ambiguous")
        self.assertEqual(comparison["centers"][0]["reference_mappings"][0]["reason"], "nearly_planar")
        coincident = TETRAHEDRON.copy()
        coincident[1] = coincident[2]
        self.assertEqual(audit.compare_stereo(self.reference, named("C(F)(Cl)(Br)I", coincident))["status"],
                         "ambiguous")
        missing = Chem.Mol(self.reference)
        missing.RemoveAllConformers()
        self.assertEqual(audit.compare_stereo(self.reference, missing)["status"], "unknown")
        degenerate = TETRAHEDRON.copy()
        degenerate[1] = 0.
        self.assertEqual(audit.compare_stereo(self.reference, named("C(F)(Cl)(Br)I", degenerate))["status"],
                         "unknown")

    def test_equivalent_terminal_atoms_have_no_assessable_center(self):
        symmetric = named("C(F)(F)(Br)I", TETRAHEDRON)
        exchanged = TETRAHEDRON[[0, 2, 1, 3, 4]]
        result = audit.compare_stereo(symmetric, named("C(F)(F)(Br)I", exchanged))
        self.assertEqual((result["status"], result["centers"]), (audit.NO_CENTER, []))

    def test_invalid_reference_selection_or_graph(self):
        with self.assertRaisesRegex(ValueError, "Expected one"):
            audit.inspect(STRUCTURE, CCD, "ZZZ")
        with self.assertRaisesRegex(ValueError, "requires"):
            audit.inspect(STRUCTURE, CCD, "B", ins_code="A")
        with self.assertRaisesRegex(ValueError, "different heavy"):
            audit.compare_stereo(self.reference, named("C(F)(Cl)(Br)N", TETRAHEDRON))

    def test_optional_heavy_pose_file(self):
        original = audit.heavy(read_ccd(CCD)[0])
        names = audit.names(original)
        points = original.GetConformer().GetPositions() * [-1, 1, 1]
        document = gemmi.cif.Document()
        block = document.add_new_block("synthetic")
        loop = block.init_loop("_atom_site.", ("label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z",
                                                "pdbx_PDB_model_num"))
        for label, xyz in zip(names, points, strict=True):
            loop.add_row([gemmi.cif.quote(label), *map(str, xyz), "1"])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "poses.cif"
            document.write_file(str(path))
            result = audit.inspect(STRUCTURE, CCD, "B", poses=path)
        self.assertEqual(result["references"][""]["poses"][0]["status"], "opposite")
        self.assertEqual(result["references"][""]["poses"][0]["rank"], 1)

    def test_ranked_pose_graph_integrity(self):
        ligand = named("C(F)(Cl)(Br)I", TETRAHEDRON)
        header = ("data_pose\nloop_\n_atom_site.label_atom_id\n_atom_site.pdbx_PDB_model_num\n"
                  "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.type_symbol\n")
        atoms = [f"{a.GetProp('ccd_name')} 3 {x} {y} {z} {a.GetSymbol()}\n"
                 for a, (x, y, z) in zip(ligand.GetAtoms(), TETRAHEDRON, strict=True)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ranked.cif"
            path.write_text(header + "".join(reversed(atoms)) + "H01 3 0 2 3 H\n")
            (model, pose), = audit.ranked_poses(path, ligand)
            self.assertEqual(model, 3)
            np.testing.assert_array_equal(pose.GetConformer().GetPositions(), TETRAHEDRON)
            for extra, reason in [("", "Missing"), (atoms[0] * 2, "Duplicate"),
                                  (atoms[0].replace(" C\n", " N\n"), "Unexpected"),
                                  (atoms[0] + "X 3 0 0 0 N\n", "Unexpected"),
                                  ("C_0 3 nan 0 0 C\n", "Nonfinite")]:
                with self.subTest(reason=reason):
                    path.write_text(header + "".join(atoms[1:]) + extra)
                    with self.assertRaisesRegex(ValueError, reason):
                        list(audit.ranked_poses(path, ligand))


if __name__ == "__main__":
    unittest.main()
