import unittest
import numpy as np
from scipy.sparse import csr_matrix
from .screen import normalize, rank_library, select_columns
from benchmarks.gpu.screen_stats import compare


class AssayTests(unittest.TestCase):
    def test_selection(self):
        y = np.arange(16) < 8
        matrix = csr_matrix(np.column_stack([y, ~y, np.ones(16), np.arange(16) < 3]))
        np.testing.assert_array_equal(select_columns(matrix, y), [0, 1])
        with self.assertRaises(ValueError):
            select_columns(matrix, np.zeros(16))

    def test_training_only(self):
        a = np.arange(9).reshape(3, 3)
        expected = normalize(a, a, 2)
        a[-1] = 9999
        np.testing.assert_array_equal(normalize(a, a, 2)[:2], expected[:2])

    def test_ranking(self):
        a = np.arange(48).reshape(12, 4)
        args = (
            a,
            a,
            np.arange(8) < 2,
            np.arange(8),
            np.arange(4),
            np.array([True, False, True, True]),
        )
        order, scores = rank_library(*args, steps=2)
        self.assertEqual(scores.shape, (3, 4))
        self.assertEqual(order[1], 1)
        np.testing.assert_array_equal(np.sort(order), np.arange(4))
        np.testing.assert_array_equal(rank_library(*args, steps=2)[0], order)
        with self.assertRaises(ValueError):
            rank_library(*args[:4], np.zeros(4), args[-1], steps=1)

    def test_paired(self):
        rows = [
            dict(
                panel="full",
                target=t,
                assay=i,
                method=m,
                n=100,
                actives=1,
                cutoff=1,
                cutoff_0_1=1,
                hits=h,
                hits_0_1=h,
                ap=0.1 + h * 0.2,
            )
            for i, t in enumerate(["a", "a", "b"])
            for m, h in [("base", 0), ("test", int(t == "a"))]
        ]
        keys, delta, point, _ = compare(rows, "test", "base")
        self.assertEqual(keys, ["a", "b"])
        np.testing.assert_allclose(point, [2, 2, 0.1])
        with self.assertRaises(ValueError):
            compare(rows[:-1], "test", "base")
