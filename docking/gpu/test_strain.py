import unittest
import numpy as np
from rdkit import Chem
from .strain import flexible_weight, strain_delta


class StrainTest(unittest.TestCase):
    def test_transform(self):
        mol = Chem.MolFromSmiles("CCCO")
        ref = np.array([[0, 0, 0], [1.5, 0, 0], [2, 1.4, 0], [3.4, 1.5, 0.0]])
        self.assertAlmostEqual(
            strain_delta(mol, ref, ref[:, [1, 2, 0]] + 10), 0, places=5
        )
        with self.assertRaises(ValueError):
            strain_delta(mol, ref, ref[:-1])

    def test_boundaries(self):
        np.testing.assert_allclose(
            flexible_weight([-1, 0, 5, np.nan]), [1, 1, np.exp(-1), 0.5]
        )
