"""Voting should respond to independent support and preserve symmetry."""

import unittest
from types import SimpleNamespace
import numpy as np
from docking.keystone import rondo
from docking.rapids.ford import pair_distances


class Voting(unittest.TestCase):
    def test_single_search_repetition(self):
        pos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 6.0, 6.0])
        d = (pos[:, None] - pos) ** 2
        w = np.ones(8)
        search = np.array([0, 0, 0, 0, 0, 1, 2, 3])
        v = rondo.support(d, w, search)
        self.assertEqual(set(v), set(rondo.STYLES))
        self.assertLess(v["common"][-1], v["common"][0])
        self.assertGreater(v["equal"][-1], v["equal"][0])
        self.assertGreater(v["robust"][-1], v["robust"][0])
        with self.assertRaises(ValueError):
            rondo.support(d, w, np.zeros(len(w)))

    def test_global_translation(self):
        rng = np.random.default_rng(445)
        n = 72
        xyz = rng.normal(size=(n, 6, 3))
        s = SimpleNamespace(ligand=xyz[0], symmetry=[np.arange(6)])
        z = rng.normal(size=n)
        ids = np.repeat(np.arange(2), n // 2)
        m, choice = rondo.regions(s, xyz, z, ids)
        other, compare = rondo.regions(s, xyz + 3, z + 7, ids)
        self.assertEqual(choice, compare)
        np.testing.assert_allclose(m.d2, other.d2, atol=1e-8)
        np.testing.assert_allclose(m.d2, pair_distances(xyz[m.indices], s.symmetry))
        self.assertEqual(len(m.indices), 48)


if __name__ == "__main__":
    unittest.main()
