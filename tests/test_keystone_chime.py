"""The contact vote must only depend on the proposed ensemble for this input."""

from importlib.util import find_spec
import unittest
from types import SimpleNamespace
import numpy as np


@unittest.skipUnless(find_spec("docking.keystone._chime"), "Build the Chime extension")
class ChimeTests(unittest.TestCase):
    def setUp(self):
        self.system = SimpleNamespace(
            symmetry=[[0, 1, 2], [1, 0, 2]],
            protein=np.zeros((1, 8)),
            ligand=np.zeros((3, 4)),
        )
        self.xyz = np.array([[[3.7, 0.0, 0.0], [9.0, 0.0, 0.0], [11.0, 0.0, 0.0]]] * 5)
        self.source = np.array([0, 0, 1, 1, 2])
        self.cost = np.zeros(5)

    def test_leave_other_out(self):
        from docking.keystone.chime import terms

        self.xyz[[1, 4]] += 10
        names, x = terms(self.system, self.xyz, self.source, self.cost)
        self.assertEqual(len(names), 80)

        def col(k):
            return x[:, names.index("chime.atom." + k)]

        np.testing.assert_allclose(col("present"), [1, 0, 1, 1, 0])
        np.testing.assert_allclose(col("repeat"), [0, 0, 1, 1, 0])
        np.testing.assert_allclose(col("other"), [0.5, 0, 0.25, 0.25, 0])
        np.testing.assert_allclose(col("least"), np.zeros(5))

    def test_equivalence_closure(self):
        from docking.keystone.chime import orbits, terms

        np.testing.assert_array_equal(orbits(4, [[0, 2, 3, 1]]), [0, 1, 1, 1])
        np.testing.assert_array_equal(orbits(3, self.system.symmetry), [0, 0, 2])
        np.testing.assert_array_equal(
            orbits(4, [[1, 0, 2, 3], [0, 2, 1, 3]]), [0, 0, 0, 3]
        )
        _, a = terms(self.system, self.xyz, self.source, self.cost)
        self.xyz[1:4] = self.xyz[1:4][:, [1, 0, 2]]
        _, b = terms(self.system, self.xyz, 2 - self.source, self.cost + 9.0)
        np.testing.assert_allclose(a, b)
        self.xyz[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            terms(self.system, self.xyz, self.source, self.cost)


if __name__ == "__main__":
    unittest.main()
