import unittest
import numpy as np
from .portfolio import merge
from .selector import evidence, fit, promote


class SelectorTests(unittest.TestCase):
    def test_evidence(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(27, 8, 3))
        s = rng.normal(size=27)
        a, b = evidence(x, s)
        c, d = evidence(4 + x[:, ::-1, ::-1], s + 7)
        np.testing.assert_allclose(a, c, atol=1e-12)
        np.testing.assert_allclose(b, d, atol=1e-12)
        ix = merge(x, *np.arange(27).reshape(3, 9), logits=s)
        self.assertEqual(ix[0], a.argmax())
        np.testing.assert_array_equal(promote(ix, a, b, np.zeros(b.shape[1])), ix)
        with self.assertRaises(ValueError):
            evidence(x[:-1], s)
        with self.assertRaises(ValueError):
            promote(ix[::-2], a, b, np.zeros(b.shape[1]))

    def test_fit(self):
        x = np.eye(3).repeat(9, axis=0)
        y = x[:, -1] > 0
        a = np.zeros(27)
        w = fit([(a, x, y)])
        order = promote(np.arange(27), a, x, w)
        self.assertEqual(order[0], 18)
        self.assertTrue(np.all(np.diff(order[1:]) > 0))
        np.testing.assert_allclose(fit([(a, x, y), (a, x, ~y)]), 0, atol=1e-8)
        with self.assertRaises(ValueError):
            fit([(a, x, np.zeros(27, bool))])
