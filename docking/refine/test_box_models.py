"""CPU-only invariants of the candidate selectors and the second search."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gemmi
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.ligand_preparation import write_ccd
from benchmarks.run import read_ccd_block
from . import box, crosswind, kestrel, osprey, sounder_tree


class TestVote(unittest.TestCase):
    def test_tree_equality_and_invalid_weights(self):
        def integers(*values):
            return np.array(values, np.int32)

        tree = sounder_tree.Forest(
            integers(0, 1),
            integers(0, 1),
            np.array([0.5, 1.0]),
            integers(-1, -3),
            integers(-2, -4),
            np.array([-3.0, 3.0, -2.0, 2.0]),
            2,
        )
        x = np.array([[0.5, 1.0], [0.5001, 1.0], [0.0, 9.0], [5.0, 5.0]])
        np.testing.assert_array_equal(tree.predict(x), [-5.0, 1.0, -1.0, 5.0])
        for changed in (
            dict(left=integers(0, -3)),
            dict(width=1),
            dict(right=integers(-2, -5)),
            dict(threshold=np.array([0.5, np.nan])),
        ):
            with self.assertRaises(ValueError):
                replace(tree, **changed)
        with self.assertRaises(ValueError):
            tree.predict([[np.nan, 0.0]])

    def test_corresponding_atoms_keep_the_common_coordinate_frame(self):
        graph = Chem.MolFromSmiles("O=C=O")
        x = np.array([[-1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
        poses = np.stack([x, x[::-1], x + [3.0, 4.0, 0.0]])
        d2 = crosswind.distances(poses, graph)
        np.testing.assert_allclose(d2, [[0.0, 0.0, 25.0], [0.0, 0.0, 25.0], [25.0, 25.0, 0.0]])
        weights = [2.0, 1.0, -1.0]
        order = np.array([2, 0, 1])
        scores = crosswind.agreement(d2, weights)
        np.testing.assert_allclose(
            scores[order], crosswind.agreement(d2[order][:, order], np.take(weights, order))
        )
        self.assertEqual(scores.argmax(), 0)
        with self.assertRaises(ValueError):
            crosswind.agreement(d2, weights, source=[1, 2])

    def test_vote_is_finite_and_grouped(self):
        votes = [2.0, 1.0, -1.0]
        same = np.array(votes) * 2.0
        np.testing.assert_allclose(box.wing(votes, [same]), box.standard(votes))
        np.testing.assert_allclose(box.combine(votes, votes, [same, same]), box.standard(votes))
        for invalid in ([], [[1]], [np.nan]):
            with self.assertRaises(ValueError):
                box.standard(invalid)
        with self.assertRaises(ValueError):
            box.wing(votes, [])

    def test_overlap_tracks_an_atom_across_poses(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=(10, 6, 3))
        x[1, 2] = x[0, 2]
        near, broad = osprey.overlap(x)
        self.assertAlmostEqual(near[2, 0, 1], 1.0)
        self.assertTrue(np.all(near <= broad))
        np.testing.assert_array_equal(np.diagonal(broad, axis1=-1, axis2=-2), 0.0)
        moved = x[:, :, (1, 2, 0)] + [9.0, 17.0, 2.0]
        np.testing.assert_allclose(near, osprey.overlap(moved)[0], atol=1.0e-12)


class TestKestrel(unittest.TestCase):
    def test_alternates_are_deterministic_and_complete(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            mol = Chem.AddHs(Chem.MolFromSmiles("CCOCC[C@H](O)C1CCCCC1"))
            self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=351), 0)
            original = write_ccd(mol, work, 1)
            before = original.read_bytes()
            left, right = work / "left.cif", work / "right.cif"
            a = kestrel.append(original, left, trials=6)
            b = kestrel.append(original, right, trials=6)
            self.assertEqual(a, b)
            self.assertEqual(left.read_bytes(), right.read_bytes())
            self.assertEqual(original.read_bytes(), before)
            self.assertTrue(a["selected"])
            block = gemmi.cif.read_file(str(left)).sole_block()
            mol, names = read_ccd_block(block)
            rows = block.find("_docking_conformer.", kestrel.COLUMNS)
            self.assertEqual(len(rows), mol.GetNumAtoms() * len(a["selected"]))
            for i in range(len(a["selected"])):
                self.assertEqual({r.str(1) for r in rows if int(r.str(0)) == i + 1}, set(names))
            with self.assertRaises(ValueError):
                kestrel.append(original, original)

    def test_rigid_query_keeps_its_geometry(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
        shapes, info = kestrel.conformers(mol, seed=1, limit=4)
        self.assertEqual(shapes, [])
        self.assertEqual(info["embedded"], 0)
