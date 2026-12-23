import unittest
import numpy as np
from .portfolio import merge


class PartialTests(unittest.TestCase):
    def test_flexible_tail(self):
        x = np.zeros((2, 4, 3))
        x[1, -1, 0] = 4
        for w in [0, 0.5, 1]:
            ids, gains = merge(x, [0], [1], return_gains=True, partial_weight=w)
            expected = (1 - w) * np.exp(-2) + w * (3 + np.exp(-8)) / 4
            np.testing.assert_array_equal(ids, [0, 1])
            np.testing.assert_allclose(gains, [(1 + expected) / 2, (1 - expected) / 2])
        for bad in (-1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                merge(x, [0], [1], partial_weight=bad)

    def test_common_motion_and_atom_order(self):
        x = np.random.default_rng(12).normal(size=(9, 12, 3))

        def rank(x):
            return merge(
                x,
                [0, 1, 2],
                [3, 4, 5],
                [6, 7, 8],
                partial_weight=0.5,
                return_gains=True,
            )

        a, b = rank(x)
        c, d = rank(x[:, ::-1, ::-1] + 8)
        np.testing.assert_array_equal(a, c)
        np.testing.assert_allclose(b, d)
