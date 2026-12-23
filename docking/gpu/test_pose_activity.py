import unittest
import numpy as np
from .pose_activity import margins, adjust, paired_score, pool


class PoseActivityTests(unittest.TestCase):
    def test_competing_slates(self):
        x = np.array([[1000.0, 1001.0, 998.0, 997.0], [2.0, 1.0, 4.0, -1.0]])
        y = x * 0.25
        m = margins(x, y)
        rev = margins(x[:, ::-1], y[:, ::-1])
        np.testing.assert_allclose(m["combined"], -rev["combined"])
        np.testing.assert_allclose(margins(x + 20, y - 3)["combined"], m["combined"])
        with self.assertRaises(ValueError):
            margins(x[:, :3], y[:, :3])

    def test_pool(self):
        x = np.array([1.0, 1.0, 1.0, 1.0])
        f = np.arange(20).reshape(4, 5)
        got = pool(x, x, f, 2)
        np.testing.assert_allclose(got, f.reshape(2, 2, 5).mean(1) / 2)
        with self.assertRaises(ValueError):
            pool(x, x, f, 0)

    def test_matched(self):
        pair = np.array([[[1.0, 0], [0, 0]], [[0.0, 1.0], [0, 0]]])
        train = np.stack([pair] * 8)
        score = paired_score(train, pair)
        self.assertGreater(score[0], score[1])
        np.testing.assert_allclose(paired_score(train[:, ::-1], pair), -score)
        np.testing.assert_allclose(paired_score(train, pair, displaced=True), 0)
        with self.assertRaises(ValueError):
            paired_score(train[:-1], pair)

    def test_slots(self):
        a = np.arange(8)[::-1]
        b = adjust(a, np.arange(8), [3, 4], [1.0, -1.0])
        np.testing.assert_array_equal(b, [7, 6, 5, 3, 4, 2, 1, 0])
        np.testing.assert_array_equal(a, np.arange(8)[::-1])
        with self.assertRaises(ValueError):
            adjust(a, a, [0, 0], [1, 2])
        with self.assertRaises(ValueError):
            adjust(a, a, [0], [np.nan])
