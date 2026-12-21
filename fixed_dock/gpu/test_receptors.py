import unittest
import numpy as np
from .receptors import align, rerank
from .portfolio import merge


class ReceptorTests(unittest.TestCase):
    def test_motion(self):
        x = np.random.default_rng(4).normal(size=(40, 3)) * 10
        y = x[:, [1, 2, 0]] + 4
        src = dict(enumerate(x))
        target = dict(enumerate(y))
        target[0] = x[0] + 10
        rot, t = align(src, target)
        np.testing.assert_allclose(x @ rot + t, y)
        self.assertAlmostEqual(np.linalg.det(rot), 1)
        self.assertIsNone(align({}, target))

    def test_transfer(self):
        x = np.arange(27)[:, None, None] * np.ones((27, 3, 3)) * 4
        s = np.linspace(1, 0, 27)
        np.testing.assert_array_equal(
            rerank(x, s, []), merge(x, *np.arange(27).reshape(3, 9), logits=s)
        )
        y = x.copy()
        y[:] = x[8]
        self.assertEqual(rerank(x, s, [(y, s)])[0], 8)
        with self.assertRaises(ValueError):
            rerank(x, s, [(y[:, :2], s)])
