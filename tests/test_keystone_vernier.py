"""Verify the geometry and aggregation behind the Truss orientation audit."""

import unittest
from copy import deepcopy

import numpy as np

from research.keystone.rivet import recount, vernier
from research.keystone.verify import HERE, read


class OrientationCheck(unittest.TestCase):
    def setUp(self):
        self.frame = np.array(
            [[3, 0, 0], [-2, 0, 0], [0, 3, 2], [1, 0, -2], [1, -2, 1]], float
        )
        self.frame -= self.frame.mean(axis=0)
        self.other = self.frame * np.array([-1, -1, 1])

    def test_alignment_forbids_reflection_and_does_not_translate_for_free(self):
        self.assertAlmostEqual(
            vernier.aligned_distance(self.frame, self.other + 3.0), 0.0
        )
        self.assertTrue(vernier.orientation(self.frame, self.other))
        self.assertFalse(vernier.orientation(self.frame, self.other + 1.0))
        self.assertFalse(vernier.orientation(self.frame, self.frame))
        self.assertGreater(vernier.aligned_distance(self.frame, -self.frame), 1.0)
        self.assertFalse(vernier.orientation(self.frame, -self.frame))
        with self.assertRaises(ValueError):
            vernier.aligned_distance(self.frame, self.other[:-1])

    def test_thresholds_ties_and_order(self):
        # Only 0 against 1 and 4 qualify. Pose 4 is too far away to be
        # a pure rotation. Pose 5 is outside the fixed list of five.
        xyz = np.array(
            [self.frame, self.other, self.frame, self.frame, self.other + 2, self.other]
        )
        x = np.array(
            [[1, 1, 1], [0, 1, 2], [2, 1, 5], [2, 2, 1], [3, 1.0000005, 0], [0, 3, 3]]
        )
        actual = vernier.votes(x, xyz, [1, 0, 0, 0, 0, 0], [2, 3.001, 1.5, 3, 4, 5])
        np.testing.assert_array_equal(
            actual, [[1, 2, 30, 0, 0, 60, 30, 0], [1, 1, 60, 0, 0, 60, 0, 0]]
        )
        self.assertEqual(vernier.votes(x, xyz, [0] * 6, [2, 4, 4, 4, 4, 4]).sum(), 0)
        with self.assertRaises(ValueError):
            vernier.votes(x, xyz, [1, 0, 0, 0, 0, 0], [2.1, 3, 2, 3, 4, 5])

    def test_half_credit_and_equal_group_weight(self):
        rows = np.zeros((3, 2 + 2 * len(vernier.TERMS)), int)
        rows[0, :4] = 1, 1, 60, 0
        rows[1, :4] = 4, 24, 0, 240
        r = vernier.summary(rows)
        self.assertEqual((r["pairs"], r["groups"], r["cases"]), (25, 2, 5))
        self.assertAlmostEqual(r["values"]["search support"]["mean"], 0.75)
        self.assertAlmostEqual(r["values"]["search support"]["tie"], 0.5)
        self.assertAlmostEqual(
            r["values"]["search support minus candidate score"]["mean"], 0.75
        )
        self.assertEqual(vernier.summary(rows[2:])["values"], {})

    def test_published_groups_and_subsets(self):
        c = vernier.inspect()
        r = c["cross"]["orientation"]["all"]
        self.assertEqual((r["pairs"], r["cases"], r["groups"]), (626, 410, 34))
        for name, value in [
            ("search support", 86.1),
            ("candidate score", 73.4),
            ("unweighted", 73.8),
            ("bridge", 50.7),
        ]:
            self.assertEqual(round(100 * r["values"][name]["mean"], 1), value)
        self.assertEqual(c["cross"]["separated"]["lost"]["cases"], 102)
        self.assertEqual(c["cross"]["orientation"]["small"]["cases"], 166)
        self.assertEqual(c["cross"]["separated"]["truss_miss"]["cases"], 601)
        self.assertEqual(c["redock"]["orientation"]["all"]["groups"], 50)

    def test_corrupted_ledger_fails(self):
        source = read(HERE, "vernier")
        studies = recount.checked()
        d = deepcopy(source)
        d["groups"]["cross"][0][0][0][2] = 10**8
        with self.assertRaises(ValueError):
            vernier.unpack(d, studies)
        d = deepcopy(source)
        d["origins"].reverse()
        with self.assertRaises(ValueError):
            vernier.unpack(d, studies)


if __name__ == "__main__":
    unittest.main()
