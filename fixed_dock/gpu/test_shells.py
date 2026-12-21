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

    def test_field_matches_exact_at_knots(self):
        from types import SimpleNamespace
        from .shells import evaluate, field

        rng = np.random.default_rng(71)
        p = rng.normal(size=(48, 11))
        p[:, :3] *= 3
        center = np.array([1.0, -2.0, 0.5])
        e = SimpleNamespace(
            protein=p, p_types=rng.integers(0, 10, len(p)), l_types=np.arange(10)
        )
        weights = rng.normal(size=(3, 10, 10, 9))
        grid = field(e, center, 4, 17, weights)
        ids = rng.integers(0, 17, size=(30, 10, 3))
        exact = evaluate(e, center - 4 + ids * 0.5, weights)
        x, y, z = ids.transpose(2, 0, 1)
        np.testing.assert_allclose(
            grid[e.l_types, z, y, x].sum(1), exact, rtol=1e-5, atol=2e-5
        )
