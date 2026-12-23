import unittest
import numpy as np
from .fusion import combine
from .landmarks import fit, reference_set


class RetrievalTests(unittest.TestCase):
    def test_fusion(self):
        valid = np.array([True, False, True, True, True])
        ids = [7, 10, 33, 8, 20]
        a = [4, 1, 0, 2, 3]
        b = [2, 1, 0, 3, 4]
        for m in ("geometric", "arithmetic", "reciprocal"):
            order = combine(a, b, ids, valid, m)
            self.assertEqual(order[1], 1)
            np.testing.assert_array_equal(order, combine(b, a, ids, valid, m))
            np.testing.assert_array_equal(combine(a, a, ids, valid, m), a)
        np.testing.assert_array_equal(combine(a, b, ids, valid), [2, 1, 0, 4, 3])
        with self.assertRaises(ValueError):
            combine(a, [1, 0, 2, 3, 4], ids, valid)

    def test_ridge(self):
        counts = np.tile(np.array([[1, 0], [0, 1], [1, 0], [0, 1]]), (1, 4))
        labels = [1, 0, 1, 0]
        groups = [1, 1, 2, 2]
        a = fit(counts, labels, groups, batch=2)
        b = fit(counts, labels, groups, batch=4)
        pred = a.predict(counts, batch=1)
        np.testing.assert_allclose(pred, b.predict(counts), atol=1e-4)
        self.assertTrue((pred[0] > pred[1]).all())
        self.assertTrue(np.isfinite(a.predict(np.zeros_like(counts))).all())
        with self.assertRaises(ValueError):
            fit(counts, [0] * 4, groups)

    def test_balance(self):
        _, n, w = reference_set([1, 1, 1, 0, 0], [1, 1, 2, 3, 4])
        self.assertEqual(n, 3)
        self.assertAlmostEqual(w[:3].sum(), 0.5)
        self.assertAlmostEqual(w[2] / w[0], 2**0.5)
