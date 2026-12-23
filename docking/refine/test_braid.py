"""Regression checks for Braid's actual-union feature and coverage definitions."""

import unittest

import numpy as np

from . import braid, precision


class BraidTests(unittest.TestCase):
    def test_site_and_box_share_provenance_and_feature_width(self):
        rng = np.random.default_rng(17)
        count, atoms = 30, 5
        xyz = rng.normal(size=(count, atoms, 3))
        elements = np.asarray([6, 7, 8, 6, 6])
        energy, evidence, preference, atom, linear, learned = (rng.normal(size=count) for _ in range(6))
        matrix = rng.normal(size=(count, len(precision.physics.NAMES)))
        summary = rng.normal(size=(count, 3 * len(precision.choice.SUMMARY_FEATURES)))
        full = rng.normal(size=(count, 104))
        ids, cold, added = np.arange(count), np.arange(20), np.arange(20, count)
        tail = (energy, matrix, evidence, preference, atom, linear, np.zeros(count), summary, full, learned, ids, cold, added)
        box = braid.features(xyz, elements, None, None, *tail)
        site = braid.features(xyz, elements, xyz[0], elements, *tail)
        self.assertEqual(box.shape, site.shape)
        self.assertEqual(box.dtype, np.float16)
        self.assertTrue(np.isfinite(box).all() and np.isfinite(site).all())
        np.testing.assert_array_equal(box[:, -8], np.isin(ids, cold))
        np.testing.assert_array_equal(box[:, -7], np.isin(ids, added))
        np.testing.assert_array_equal(box[:, -8:], site[:, -8:])

    def test_model_first_preserves_distinct_expanded_shortlist(self):
        rng = np.random.default_rng(17)
        poses = rng.normal(size=(400, 5, 3))
        evidence, preference, correction, scores = (rng.normal(size=400) for _ in range(4))
        order = braid.order(poses, evidence, preference, correction, scores, 3.2, True)
        self.assertEqual(order[0], np.argmax(scores))
        self.assertEqual(len(np.unique(order)), 24)
        self.assertTrue(np.all((order >= 0) & (order < len(poses))))


if __name__ == "__main__":
    unittest.main()
