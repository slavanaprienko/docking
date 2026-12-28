"""Finite difference tests on synthetic groups, including an isolated pose."""

from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(
    find_spec("docking.tributary._rill") and find_spec("scipy"),
    "Requires training kernels",
)
class Gradients(unittest.TestCase):
    @staticmethod
    def example():
        n = np.array([3, 1, 4])
        start = np.array([0, 3, 4])
        owner = np.repeat(np.arange(len(n)), n)
        return n, start, owner

    def test_joint_logistic_loss(self):
        from research.keystone import beacon
        from scipy.optimize import check_grad

        rng = np.random.default_rng(75)
        n, start, owner = self.example()
        z = rng.normal(size=(8, 4))
        y = np.array([1, 1, 0, 0, 0, 0, 1, 0], float)
        weights = 1.0 / (3 * n[owner])
        cond = np.array([0.1, 0.0, 0.1])
        target = y / np.maximum(1, np.add.reduceat(y, start))[owner]

        def f(b):
            return beacon.objective(b, z, y, weights, start, owner, cond, target, 0.03)

        self.assertLess(
            check_grad(lambda b: f(b)[0], lambda b: f(b)[1], rng.normal(size=5)), 2e-6
        )

    def test_vote_gradient_and_shift(self):
        from research.keystone import gyre
        from scipy.sparse import csr_matrix

        rng = np.random.default_rng(244)
        n, start, owner = self.example()
        values = rng.uniform(0.01, 0.7, (8, 8)) * (owner[:, None] == owner[None, :])
        np.fill_diagonal(values, 1.0)
        kernel = csr_matrix(values)
        target = rng.uniform(0.1, 1.0, size=8)
        weight = np.array([0.55, 0.2, 0.25])
        for temp in (1.0, 3.0, 6.0):

            def fn(x):
                return gyre.vote_loss(x, start, n, owner, kernel, target, weight, temp)

            for factor in (0.01, 1.0, 5.0):
                score = rng.normal(size=8) * factor
                loss, grad = fn(score)
                dt = 1.0e-6
                empirical = [
                    (fn(score + dt * a)[0] - fn(score - dt * a)[0]) / (2 * dt)
                    for a in np.eye(8)
                ]
                np.testing.assert_allclose(grad, empirical, atol=2.0e-6, rtol=2.0e-6)
                self.assertAlmostEqual(
                    fn(score + np.array([1.0, 3.0, -4.0])[owner])[0], loss
                )
                self.assertAlmostEqual(grad[3], 0.0)

    def test_pose_only_intercept_and_forbidden_features(self):
        from research.keystone import gyre

        n, start, owner = self.example()
        rng = np.random.default_rng(454)
        x = rng.normal(size=(8, 7))
        label = (x[:, 5] > 0).astype(float)
        results = gyre.individual(
            x.copy(), label, start, owner, 1.0 / (3 * n[owner]), [0, 1, 2, 3]
        )
        for r in results.values():
            self.assertEqual(r["weights"][:4], [0.0] * 4)
            s = x @ np.array(r["weights"]) + r["intercept"]
            self.assertGreater(s[label == 1].mean(), s[label == 0].mean())
            self.assertEqual(r["parameters"], 310)

    def test_calibration_bins(self):
        from research.keystone.beacon import reliability

        d = reliability(
            np.array([0.0, 0.1, 1.0, 0.9]), np.array([0, 0, 1, 1]), np.full(4, 0.5)
        )
        self.assertAlmostEqual(d["auc"], 1.0)
        self.assertAlmostEqual(d["brier"], 0.005)
        self.assertAlmostEqual(d["calibration_error"], 0.05)


if __name__ == "__main__":
    unittest.main()
