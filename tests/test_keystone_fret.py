"""Numerical and graph checks for the heavy-atom strain features."""

from types import SimpleNamespace
import unittest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
import numpy as np
from docking.keystone import fret


class FretTests(unittest.TestCase):
    def test_heavy_torsion(self):
        mol = Chem.MolFromSmiles("CCCC")
        xyz = np.array(
            [[0.0, 1.0, 0.3], [1.0, 0.0, 0.0], [2.4, 0.0, 0.0], [3.3, 0.75, 0.4]]
        )
        pose = Chem.Conformer(4)
        for j, p in enumerate(xyz):
            pose.SetAtomPosition(j, tuple(p))
        angle = rdMolTransforms.GetDihedralRad(pose, 0, 1, 2, 3)
        self.assertAlmostEqual(float(fret.cosine(xyz)), np.cos(angle))
        s = SimpleNamespace(
            mol=mol,
            edges=[[1], [0, 2], [1, 3], [2]],
            hinges=[[1, 2]],
            ligand=np.zeros((4, 4)),
        )
        samples = np.stack((xyz, xyz + 14.0, xyz.copy()))
        samples[2, 3, 2] = -1.0
        x, used = fret.measure(s, samples)
        self.assertTrue(used)
        self.assertEqual(x.shape, (3, 50))
        np.testing.assert_allclose(x[0], x[1], atol=2.0e-6)
        self.assertGreater(abs(x[2, 0] - x[0, 0]), 1.0e-3)
        self.assertTrue(np.all(x[:, 5:15] == 0.0))
        self.assertAlmostEqual(float(fret.contact(np.array(3.0), 3.0, 0.2)), -0.2)

    def test_no_heavy_torsion(self):
        mol = Chem.MolFromSmiles("CCO")
        s = SimpleNamespace(
            mol=mol, edges=[[1], [0, 2], [1]], hinges=[], ligand=np.zeros((3, 4))
        )
        data, ok = fret.measure(s, np.ones((5, 3, 3)))
        self.assertTrue(ok)
        self.assertTrue(np.all(data == 0.0))
        with self.assertRaises(ValueError):
            fret.measure(s, np.full((3, 3, 3), np.nan))


if __name__ == "__main__":
    unittest.main()
