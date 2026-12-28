"""Mechanics, descreening and reduction tests with synthetic molecules."""

from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(find_spec("docking.keystone._key"), "Build the physical terms")
class Mechanics(unittest.TestCase):
    def test_sphere_integral(self):
        from docking.keystone.tidepool import descreen
        from scipy.integrate import quad

        for a, r, d in (
            (1.6, 1.3, 4.0),
            (1.6, 1.3, 1.5),
            (1.7, 0.6, 0.95),
            (0.4, 1.8, 0.8),
        ):

            def shell(t):
                visible = np.clip((r * r - (t - d) ** 2) / (4 * t * d), 0.0, 1.0)
                return visible / t**2

            exact = quad(shell, a, max(a, d + r), points=[abs(d - r)])[0]
            self.assertAlmostEqual(float(descreen(a, r, d)), exact, places=8)

    def test_no_contacts_and_stiffness(self):
        from docking.keystone import bellows

        proj = np.zeros((3, 6))
        proj[:, :3] = np.eye(3)
        gaps = np.zeros(3)
        jac = np.eye(6)

        def values(mult):
            x = bellows.response(proj, gaps, np.full((4, 3), mult), jac)
            return dict(zip(bellows.NAMES, x, strict=True))

        self.assertTrue(all(x == 0 for x in values(0.0).values()))
        a, b = values(1.0), values(2.0)
        self.assertAlmostEqual(a["bellows.oil.rigid"], 1.5 * np.log(2.0))
        self.assertGreater(b["bellows.oil.rigid"], a["bellows.oil.rigid"])
        self.assertEqual(a["bellows.oil.hinges"], 0.0)
        with self.assertRaises(ValueError):
            values(-0.1)

    def test_frame_and_solvent_limit(self):
        from test_tributary import sample
        from docking.tributary import chemistry
        from docking.rapids import sluice
        from docking.keystone import bellows, tidepool

        s = chemistry.prepare(*sample())
        x = s.ligand[:, :3].copy()
        xyz = np.stack([x, x + 37.0])

        def read():
            return np.column_stack(
                (tidepool.measure(s, xyz), bellows.measure(s, sluice.Clearance(s), xyz))
            )

        y = read()
        self.assertEqual(y.shape, (2, 80))
        np.testing.assert_allclose(y[1], 0.0, atol=2.0e-5)
        self.assertGreater(np.abs(y[0]).sum(), 0.0)
        shift = np.array([0.7, -1.2, 0.93])
        xyz = xyz[:, :, [2, 0, 1]] + shift
        s.protein[:, :3] = s.protein[:, [2, 0, 1]] + shift
        s.box[0] = s.box[0, [2, 0, 1]] + shift
        np.testing.assert_allclose(read(), y, rtol=4.0e-5, atol=4.0e-5)


@unittest.skipUnless(
    all(
        find_spec("docking.keystone._" + k) for k in ("key", "skin", "trellis", "chime")
    ),
    "Build all scoring extensions",
)
class ScoreBasis(unittest.TestCase):
    def test_ridge_equivalence(self):
        from docking.keystone import truss
        from research.keystone import truss as training
        from research.tributary import flint

        rng = np.random.default_rng(9)
        x = rng.normal(size=(77, 693))
        x[:, truss.EXPOSED] = 4.0 - x[:, truss.BURIED]
        x[:, truss.INACTIVE] = 0.0
        q = training.project(x)
        self.assertEqual(q.shape, (77, 609))
        y = rng.normal(size=len(q))
        q -= q.mean(0)
        full = x - x.mean(0)
        B = flint.solve_score(
            (full.T @ full, full.T @ y), 0.01, [*range(609), *truss.BRACE]
        )
        reduced = training.fit_score(q.T @ q, q.T @ y)
        np.testing.assert_allclose(full @ B, q @ reduced, atol=1e-8)
        np.testing.assert_allclose(full @ B, full @ truss.expand(reduced), atol=1e-8)
        x[0, truss.EXPOSED[0]] += 1.0
        with self.assertRaises(ValueError):
            training.project(x)
        with self.assertRaises(ValueError):
            truss.expand(np.zeros(608))


if __name__ == "__main__":
    unittest.main()
