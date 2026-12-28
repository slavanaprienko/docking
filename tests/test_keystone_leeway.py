import unittest
from types import SimpleNamespace
import numpy as np

from docking.keystone import leeway
from docking.rapids import ford


class Leeway(unittest.TestCase):
    def test_symmetry_and_rotation(self):
        maps = [[0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2], [1, 0, 3, 2]]
        s = SimpleNamespace(symmetry=maps, ligand=np.zeros((4, 4)), hinges=[])
        rng = np.random.default_rng(37)
        points = rng.normal(size=(16, 4, 3))
        u = np.arange(len(points)) * 0.03

        def test(x):
            m = ford.Modes.select(s, x, u)
            aligned = leeway.mapped(m.points, maps)
            for j, a in enumerate(m.points):
                np.testing.assert_allclose(
                    aligned[j], ford.closest(a, m.points, maps)[0]
                )
            return leeway.support(m, aligned, leeway.centrality(s))

        a = test(points)
        b = test(points[:, maps[1]] @ np.linalg.qr(rng.normal(size=(3, 3)))[0] + 33.0)
        self.assertEqual(set(a), set(b))
        for key in a:
            np.testing.assert_allclose(a[key], b[key], atol=1.0e-9)
        np.testing.assert_allclose(a["core"], a["strong"])

    def test_tails(self):
        s = SimpleNamespace(ligand=np.zeros((7, 4)), hinges=[[1, 2, 0, 3, 2, 2, 3]])
        w = leeway.centrality(s)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertLess(w[3], w[1])
        self.assertAlmostEqual(w[2], w[1])


if __name__ == "__main__":
    unittest.main()
