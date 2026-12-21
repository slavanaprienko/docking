"""Structural invariants for restrained pose correction."""

import unittest
from types import SimpleNamespace
import numpy as np
from rdkit import Chem
from .relax import relax


class RelaxTest(unittest.TestCase):
    def setUp(self):
        self.mol = Chem.MolFromSmiles("CCCC")
        p = np.zeros((1, 11))
        p[0, 6] = 1.7
        ligand = np.zeros((1, 4, 11))
        ligand[0, :, 6] = 1.7
        self.enc = SimpleNamespace(protein=p, p_types=np.zeros(1), ligand=ligand)
        self.xyz = np.array(
            [[[2.0, 0.0, 0.0], [3.0, 1.0, 0.0], [4.0, 1.0, 1.0], [5.0, 2.0, 1.0]]]
        )

    def test_clash_and_limits(self):
        x = np.concatenate((self.xyz, self.xyz + 10))
        y = relax(self.mol, self.enc, x, device="cpu")
        self.assertGreater(np.linalg.norm(y[0, 0]), 2.5)
        np.testing.assert_allclose(x[1], y[1])
        self.assertLessEqual(np.linalg.norm(y - x, axis=-1).max(), 1.20001)
        for k in (1, 2):
            np.testing.assert_allclose(
                np.linalg.norm(y[:, :-k] - y[:, k:], axis=-1),
                np.linalg.norm(x[:, :-k] - x[:, k:], axis=-1),
                atol=2e-6,
            )
        np.testing.assert_allclose(
            y[:1], relax(self.mol, self.enc, self.xyz, device="cpu"), atol=2e-6
        )

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            relax(self.mol, self.enc, self.xyz * np.nan, device="cpu")
        with self.assertRaises(ValueError):
            relax(self.mol, self.enc, self.xyz, max_move=0, device="cpu")
