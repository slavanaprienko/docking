"""Numerical reproducibility of the released 0.9 physics model."""

import unittest
import numpy as np

from .refit import MODELS, coefficients, fit, training


class FitTests(unittest.TestCase):
    def test_reproduce(self):
        self.assertEqual(training(), (275, 150))
        values, active, error = fit()
        self.assertEqual(active, 645)
        self.assertEqual(len(values), 890)
        self.assertLess(error, 1.e-7)
        np.testing.assert_allclose(values, coefficients(MODELS), atol=1.e-10, rtol=1.e-8)

    def test_ridge_validation(self):
        for penalty in (-1., 0., float("inf"), float("nan")):
            with self.subTest(penalty=penalty), self.assertRaises(ValueError):
                fit(penalty)


if __name__ == "__main__":
    unittest.main()
