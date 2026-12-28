"""No native poses enter the prediction-side interface."""

import unittest
from types import SimpleNamespace
from importlib.util import find_spec
import numpy as np


class LocalLabels(unittest.TestCase):
    def test_same_and_symmetric_pose_have_full_credit(self):
        from research.keystone.luster import local

        s = SimpleNamespace(
            symmetry=[[0, 1, 2], [1, 0, 2]],
            ligand=np.zeros((3, 4)),
            protein=np.zeros((2, 8)),
        )
        s.protein[1, 0] = 1.5
        x = np.array([[0.0, 3.5, 0.0], [1.0, 4.6, 0.0], [3.2, 1.1, 0.0]])
        first = np.stack([x, x[[1, 0, 2]], x + 5])
        result = local(s, first, x)
        np.testing.assert_allclose(result[:2], 1.0)
        self.assertLess(np.max(result[2]), 0.1)
        s.protein[:, :3] += 10.0
        np.testing.assert_allclose(local(s, first + 10, x + 10), result, atol=1.0e-12)
        with self.assertRaises(ValueError):
            local(s, first[:, 1:], x)

    @unittest.skipUnless(
        find_spec("docking.keystone._chime"), "Build the score extensions"
    )
    def test_label_bounds_and_shift_independence(self):
        from research.keystone.glaze import target

        x = np.array([0.9, 2.4, 3.0, 6.8])
        score = np.random.default_rng(3).uniform(0, 1, (4, 5))
        y = target(x, score)
        np.testing.assert_allclose(y.mean(0), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(y[:, 0], target(x, np.ones_like(score))[:, 0])
        with self.assertRaises(ValueError):
            target(x, score + 2.0)


if __name__ == "__main__":
    unittest.main()
