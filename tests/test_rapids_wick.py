"""Independent geometric checks for explicit hydrogen repulsion."""

from dataclasses import replace
import unittest

import numpy as np
from rdkit import Chem

from test_tributary import sample
from docking.tributary import chemistry, eddy
from docking.rapids import wick


class HydrogenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = chemistry.prepare(*sample())
        cls.x = cls.s.ligand[:, :3]
        cls.y = eddy.move(
            cls.x, cls.s.hinges, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.0, 1.5])
        )
        cls.h = wick.Hydrogens(cls.s)

    def test_hydrogen_jacobian(self):
        j = eddy.jacobian(self.y, self.s.hinges)
        deriv = self.h.jacobian(self.h.positions(self.y), j)
        for k, axis in enumerate(np.eye(j.shape[1])):
            eps = 1.0e-6
            lo, hi = (
                self.h.positions(eddy.move(self.y, self.s.hinges, delta * axis))
                for delta in (-eps, eps)
            )
            np.testing.assert_allclose(deriv[:, :, k], (hi - lo) / (2 * eps), atol=3e-7)

    def test_local_frame(self):
        y = self.y
        z = wick.ease(self.s, y)
        self.assertLess(self.h.minimum(self.h.positions(y)), 0.5)
        self.assertGreater(self.h.minimum(self.h.positions(z)), 0.50)
        bonds = Chem.GetDistanceMatrix(self.s.mol)

        def measure(x):
            return np.linalg.norm(x[:, None] - x[None, :], axis=2)[bonds <= 2]

        np.testing.assert_allclose(measure(z), measure(y), atol=1.0e-11)
        for w in [[0.21, -0.73, 0.31], [0.79, 1.52, 2.13], [-2.1, 0.76, 0.1]]:
            r = eddy.rotation(np.array(w))

            def move(x):
                return x @ r + np.array([12.1, -22.0, 55.7])

            sp = self.s.protein.copy()
            sp[:, :3] = move(sp[:, :3])
            s = replace(
                self.s, protein=sp, box=np.stack([move(self.s.box[0]), self.s.box[1]])
            )
            np.testing.assert_allclose(
                self.h.positions(move(y)), move(self.h.positions(y)), atol=3e-9
            )
            np.testing.assert_allclose(wick.ease(s, move(y)), move(z), atol=3e-9)

    def test_no_op_and_limits(self):
        np.testing.assert_array_equal(wick.ease(self.s, self.x), self.x)
        np.testing.assert_array_equal(
            wick.ease(replace(self.s, hinges=[]), self.y), self.y
        )
        with self.assertRaisesRegex(ValueError, "distances"):
            wick.ease(self.s, self.x, threshold=0.8, clearance=0.5)
