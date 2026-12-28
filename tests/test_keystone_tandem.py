"""Synthetic checks for the independent-search evidence."""

import unittest
from importlib.util import find_spec
import numpy as np


@unittest.skipUnless(
    find_spec("docking.keystone._skin") and find_spec("docking.keystone._key"),
    "Build the Keystone extensions",
)
class TandemTests(unittest.TestCase):
    def setUp(self):
        self.poses = np.random.default_rng(3).normal(size=(12, 3, 3))
        self.origin = np.repeat([0, 1, 2], 4)
        self.z = np.arange(12) * 0.5
        self.maps = [np.arange(3), np.array([2, 1, 0])]

    def test_symmetry_rotation_and_offset(self):
        from docking.keystone.tandem import evidence

        base = self.poses
        n, a = evidence(base, self.z, base[:2], self.origin, self.maps)
        r = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        names, b = evidence(
            base[:, ::-1] @ r + 1, self.z + 18, base[:2] @ r + 1, self.origin, self.maps
        )
        self.assertEqual(n, names)
        self.assertEqual(len(n), 40)
        np.testing.assert_allclose(a, b, atol=1e-6)
        self.assertEqual(a[0, n.index("witness.nearest.search0")], 0.0)

    def test_localized_agreement_and_reject_partial(self):
        from docking.keystone.tandem import evidence

        xyz = self.poses.copy()
        xyz[:, 0, 0] = self.origin * 100.0
        names, x = evidence(xyz, self.z, xyz[[1, 8]], self.origin, self.maps)
        at = names.index("witness.support1.4.search0")
        self.assertGreater(x[0, at], x[1, at])
        with self.assertRaises(ValueError):
            evidence(xyz[:8], self.z[:8], xyz[[1]], self.origin[:8], self.maps)
        self.z[4] = np.nan
        with self.assertRaises(ValueError):
            evidence(xyz, self.z, xyz[[1]], self.origin, self.maps)


if __name__ == "__main__":
    unittest.main()
