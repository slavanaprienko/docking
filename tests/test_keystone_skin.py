"""Surface tests on synthetic points. No benchmark inputs."""

from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(find_spec("docking.keystone._skin"), "Build the surface extension")
class Skin(unittest.TestCase):
    def test_invariant_surface_integral(self):
        from test_tributary import sample
        from docking.tributary import chemistry
        from docking.keystone import skin

        sys = chemistry.prepare(*sample())
        x = sys.ligand[:, :3]
        xyz = np.stack([x, x + np.array([0.8, 0.3, 0.0])])
        names, a = skin.measure(sys, xyz)
        self.assertEqual(len(names), 144)
        self.assertEqual(len(set(names)), 144)
        r = np.linalg.qr(np.random.default_rng(545).normal(size=(3, 3)))[0]
        r[:, 0] *= np.linalg.det(r)
        sys.protein[:, :3] = sys.protein[:, :3] @ r + np.array([0.0, 12.0, 2.0])
        _, b = skin.measure(sys, (xyz @ r + np.array([0.0, 12.0, 2.0]))[::-1])
        np.testing.assert_allclose(a, b[::-1], atol=2e-6, rtol=2e-6)
        self.assertFalse(np.allclose(a[0], a[1]))

    def test_single_atom_shell_and_complementarity(self):
        from docking.keystone import _skin
        from docking.tributary.chemistry import K

        ligand = np.array([[K["O"], 0, 0, 1, -0.25]], float)
        receptor = np.array([[0.0, 0.0, 0.0, K["NH"], 3, 1, 0, 0]])
        x = np.array([[[2.88, 0.0, 0.0]], [[20.0, 0.0, 0.0]]])
        terms = _skin.names()
        z = _skin.measure(receptor, ligand, [[]], x)
        expected = 4 * np.pi * (1.55 + 1.40) ** 2
        np.testing.assert_allclose(z[:, terms.index("skin.patch.accessible")], expected)
        self.assertGreater(z[0, terms.index("skin.patch.buried")], 0.0)
        self.assertAlmostEqual(z[1, terms.index("skin.patch.buried")], 0.0)
        self.assertGreater(z[0, terms.index("skin.facing.acceptor")], 0.0)
        receptor[0, 3] = K["O"]
        c = _skin.measure(receptor, ligand, [[]], x)
        self.assertEqual(c[0, terms.index("skin.facing.acceptor")], 0.0)
        self.assertGreater(c[0, terms.index("skin.facing.conflict")], 0.0)
        with self.assertRaises(ValueError):
            _skin.measure(receptor, ligand, [[]], x * np.nan)
        with self.assertRaises(ValueError):
            _skin.measure(receptor, ligand, [[1]], x)


if __name__ == "__main__":
    unittest.main()
