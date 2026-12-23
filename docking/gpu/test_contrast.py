import unittest
import numpy as np
from .contrast import describe, blend


class ContrastTests(unittest.TestCase):
    def test_invariance(self):
        rng = np.random.default_rng(72)
        x = rng.integers(-127, 128, size=(8, 7, 222), dtype=np.int8)
        xyz = rng.normal(size=(8, 7, 3))
        order = rng.permutation(8)
        base = describe(dict(scalar=x, pos=xyz))
        changed = describe(dict(scalar=x[order, ::-1], pos=xyz[order, ::-1, ::-1] + 3))
        self.assertEqual(base.shape, (8, 896))
        np.testing.assert_allclose(changed, base[order], atol=2e-6)
        self.assertTrue(np.isfinite(describe(dict(scalar=x[:1], pos=xyz[:1]))).all())
        with self.assertRaises(ValueError):
            describe(dict(scalar=x, pos=xyz[1:]))

    def test_independent_slates(self):
        a = np.arange(16, dtype=float).reshape(2, 8)
        b = a[:, ::-1]
        np.testing.assert_allclose(blend(3 * a + 12, a), a)
        np.testing.assert_allclose(blend(a, b)[1], blend(a[1], b[1]))
        self.assertTrue(np.isfinite(blend(0 * a, b)).all())
        with self.assertRaises(ValueError):
            blend(a, b[:1])
