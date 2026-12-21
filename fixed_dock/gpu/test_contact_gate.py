"""Calibration cannot depend on the absolute frame or arbitrary logit offsets."""

import unittest
import numpy as np
from .contact_gate import evidence, adjust, fit, shortlist


class GateTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(41)
        self.x = rng.normal(size=(27, 6, 3))
        self.a, self.b = rng.normal(size=(2, 27))

    def test_invariants(self):
        x, a, b = self.x, self.a, self.b
        np.testing.assert_allclose(adjust(x, a, b, np.zeros(7)), a + b)
        baseline, features = evidence(x, a, b)
        offset, f = evidence(x[:, :, ::-1] + 4, a + 3, b - 2)
        np.testing.assert_allclose(f, features, atol=1e-12)
        np.testing.assert_allclose(offset, baseline + 0.5)
        self.assertTrue(np.isfinite(evidence(x, a * 0, b * 0)[1]).all())

    def test_fit(self):
        base, f = evidence(self.x, self.a, self.b)
        mask = np.arange(27) == 0
        w = fit([(base, f, mask)], adaptive=False)
        np.testing.assert_array_equal(w[2:], 0)
        self.assertTrue(np.isfinite(fit([(base, f, mask)], balance=True)).all())
        with self.assertRaises(ValueError):
            fit([(base, f, ~np.ones(27, bool))])

    def test_keep_winner(self):
        x = self.x.copy()
        x[26] = x[2]
        x[24] = x[25]
        scores = np.arange(27)
        ids = shortlist(2, scores, x)
        np.testing.assert_array_equal(ids[:3], [2, 25, 23])
        self.assertEqual(len(ids), 25)
        np.testing.assert_array_equal(shortlist(2, scores)[:3], [2, 26, 25])
        with self.assertRaises(ValueError):
            shortlist(-1, scores)
