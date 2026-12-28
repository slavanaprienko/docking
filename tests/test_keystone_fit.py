"""Synthetic invariants for the multimodal search and scoring comparisons."""

import unittest
from importlib.util import find_spec
import numpy as np


@unittest.skipUnless(
    find_spec("docking.keystone._key")
    and find_spec("docking.keystone._chime")
    and find_spec("docking.keystone._skin"),
    "Build the score extensions",
)
class Fitting(unittest.TestCase):
    def test_balancing_and_centering(self):
        from research.keystone.cadence import MODES, preference

        rnd = np.random.default_rng(42)
        x = rnd.normal(size=(12, 15)).astype("f")
        d = rnd.uniform(1.5, 3.5, len(x))
        for m in MODES:
            a, b, w, s = preference(x, d, [3, 5, 4], 0.03, m)
            w = w / w.sum()
            self.assertGreater(s, 0.0)
            np.testing.assert_allclose(w @ a, 0.0, atol=5e-7)
            np.testing.assert_allclose(w @ b, 0.0, atol=1e-12)
            if m == "balanced":
                np.testing.assert_allclose(np.add.reduceat(w, [0, 3, 8]), 1.0 / 3.0)
        with self.assertRaises(ValueError):
            preference(x, d, [2, 5, 4], 0.04, "shared")

    def test_permutation_of_equally_labeled_poses(self):
        from research.keystone.cadence import MODES, preference

        rnd = np.random.default_rng(11)
        x = rnd.normal(size=(24, 15)).astype("f")
        d = rnd.uniform(0.1, 3.5, len(x))
        idx = np.r_[rnd.permutation(8), 8 + rnd.permutation(8), 16 + rnd.permutation(8)]
        for m in MODES:
            a, b, w, s = preference(x, d, [8] * 3, 0.02, m)
            f, g, v, u = preference(x[idx], d[idx], [8] * 3, 0.02, m)
            np.testing.assert_allclose(f, a[idx], atol=6e-7)
            np.testing.assert_allclose(g, b[idx], atol=1e-6)
            np.testing.assert_allclose(v, w[idx], atol=1e-8)
            self.assertEqual(s, u)

    def test_branch_order_independent_of_sorted_json(self):
        from research.keystone.motif import membership, subset

        counts = {"first": 2, "folio": 5, "polish": 4, "reach": 1, "spare": 3}
        b = membership(counts)
        np.testing.assert_array_equal(b, [0, 0, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4])
        self.assertEqual(subset(b, ("first", "reach", "spare")).sum(), 6)
        with self.assertRaises(ValueError):
            membership({**counts, "reach": 0})

    def test_conservative_count(self):
        from research.keystone.census import parameters

        for name, count in (
            ("rigid", 881),
            ("coupled", 915),
            ("strong", 915),
            ("mixed", 1288),
        ):
            self.assertEqual(parameters("dovetail", name, {}, None), count)
            self.assertEqual(
                parameters("dovetail", name + "-select", {}, None), count + 250
            )


if __name__ == "__main__":
    unittest.main()
