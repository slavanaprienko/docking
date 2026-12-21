import unittest
import numpy as np
from .portfolio import merge
from .shells import shells


class ShellTests(unittest.TestCase):
    def test_knots(self):
        pos = np.zeros((4, 1, 3))
        pos[:, 0, 0] = [2.0, -2.25, 6.25, 6.5]
        a = shells([[0, 0, 0]], [[1, 0, 0]], [7], pos, [3])
        np.testing.assert_allclose(a[:, 0].sum((1, 2, 3)), [1, 1, 0.5, 0])
        np.testing.assert_allclose(a[:, 1, 3, 7, 0], [1, -0.5, 0, 0])
        np.testing.assert_allclose(a[:, 2], -a[:, 0])
        np.testing.assert_array_equal(
            a, shells([[4, 4, 4]], [[0, 0, 1]], [7], pos[:, :, ::-1] + 4, [3])
        )
        with self.assertRaises(ValueError):
            shells([[0, 0, 0]], [[0, 0, 1]], [10], pos, [3])

    def test_tilt(self):
        xyz = np.arange(9).reshape(3, 1, 3)
        groups = ([0], [1], [2])
        order, gains = merge(xyz, *groups, logits=[0, 0, 10], return_gains=True)
        self.assertEqual(order[0], 2)
        self.assertAlmostEqual(gains.sum(), 1.0)
        with self.assertRaises(ValueError):
            merge(xyz, *groups, logits=[1, 2])
