"""Numerical and input-contract checks for the orientation studies."""

import unittest
import numpy as np
from scipy.optimize import approx_fprime

from docking.keystone import filament
from research.keystone import bolero, sight


class SelectionTests(unittest.TestCase):
    def test_sparse_limit_and_ties(self):
        x = np.c_[np.arange(9), np.full(9, 42)]
        names = ["a", "b"]
        beta = {"a": 1.0, "switch": -4.0}
        self.assertEqual(filament.pick(x, names, beta, 5), 0)
        self.assertEqual(filament.pick(x, names, beta, 9), 8)
        self.assertEqual(filament.pick(x[:1], names, beta, 9), 0)
        with self.assertRaises(ValueError):
            filament.pick(x, names, dict(beta, c=1.0), 9)
        with self.assertRaises(ValueError):
            filament.pick(x, names, beta, 7)
        with self.assertRaises(ValueError):
            filament.pick(x, names, dict(beta, switch=np.nan), 9)

    def test_joint_assessment(self):
        a = dict(rmsd=0.95, geometry=True, hit=True, failed=[])
        b = dict(rmsd=1.9, geometry=True, hit=False, failed=["clash"])
        d = [0.95, 1.9, 2.05]
        hit, strict = sight.combine(d, {"0": a, "1": b})
        np.testing.assert_array_equal(hit, [True, False, False])
        np.testing.assert_array_equal(hit, strict)
        for bad in (
            {"0": a},
            {"1": b},
            {"0": a, "1": b, "3": a},
            {"0": a, "1": dict(b, hit=True)},
        ):
            with self.assertRaises(ValueError):
                sight.combine(d, bad)
        with self.assertRaises(ValueError):
            sight.combine([0.95, 2.0004], {"0": a})

    def test_molecular_conditional(self):
        u = np.array([0.2, 0.8, 0.3, 0.45, 0.25])
        z = np.array([0.1, -0.3, 0.7, 0.1, 0.8])
        s = np.array([0, 2])
        owner = np.array([0, 0, 1, 1, 1])
        weights = np.array([0.8, 0.2])
        for event in (False, True):

            def both(v):
                return bolero.conditional(v, u, s, owner, weights, event)

            loss, grad = both(z)
            finite = approx_fprime(z, lambda v: both(v)[0], 1e-7)
            np.testing.assert_allclose(finite, grad, atol=1e-7)
            np.testing.assert_allclose(np.add.reduceat(grad, s), 0.0, atol=1e-14)
            self.assertAlmostEqual(loss, both(z + np.array([8, -12])[owner])[0])

    def test_hard_set(self):
        x = np.arange(300).reshape(100, 3).astype("f")
        d = np.arange(100)[::-1]
        v = np.full(3, -0.01)
        a, y = bolero.prepare(x, d, v)
        self.assertTrue(set(range(16)) <= set(y))
        self.assertTrue(set(range(52, 100)) <= set(y))
        self.assertLessEqual(len(a), 80)
        self.assertEqual(len(a), len(np.unique(y)))
        np.testing.assert_allclose(a.mean(0), 0, atol=4e-5)


if __name__ == "__main__":
    unittest.main()
