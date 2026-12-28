"""Projection, force derivatives and exact first-choice comparisons."""

from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(
    find_spec("docking.tributary._rill") and find_spec("scipy"),
    "Needs native search and SciPy",
)
class Motion(unittest.TestCase):
    def test_displacement_objective(self):
        from research.keystone.isobar import packet_loss

        start = np.array([0, 8, 16])
        owner = np.repeat(np.arange(3), [8, 8, 6])
        rng = np.random.default_rng(32)
        move = rng.normal(0, 0.08, 22)
        target = rng.normal(0, 0.6, 22)

        def f(x):
            return packet_loss(
                x,
                start,
                owner,
                target,
                np.array([1.0, 0.1, 0.5]),
                np.ones(3) / 3.0,
                ((2.0, 0.5, 1.0), (1.0, 0.2, 0.25)),
            )

        _, grad = f(move)
        eps = 1.0e-6
        d = [
            (f(move + eps * v)[0] - f(move - eps * v)[0]) / (2 * eps)
            for v in np.eye(len(move))
        ]
        np.testing.assert_allclose(grad, d, rtol=1.0e-5, atol=1.0e-7)

    def test_equal_coefficients(self):
        from test_tributary import sample
        from docking.tributary import chemistry, eddy
        from docking.keystone import isobar

        sys = chemistry.prepare(*sample())
        x = sys.ligand[:, :3]
        f = eddy.Field(sys)
        j, q, m = isobar.project(f, x)
        j0, v = f.design(x)
        np.testing.assert_allclose(q @ m, j0 @ v, atol=1.0e-10, rtol=1.0e-10)
        self.assertEqual(j.shape, j0.shape)
        w = np.random.default_rng(37).normal(scale=0.02, size=306)
        a = isobar.correct(f, x, w)
        b = isobar.correct(f, x, np.stack([w, w, w]))
        np.testing.assert_allclose(a, b, atol=1.0e-8)
        for i, neighbors in enumerate(sys.edges):
            for n in neighbors:
                self.assertAlmostEqual(
                    np.linalg.norm(a[i] - a[n]), np.linalg.norm(x[i] - x[n]), places=8
                )
        with self.assertRaises(ValueError):
            isobar.correct(f, x, w[:-1])


@unittest.skipUnless(
    all(
        find_spec("docking." + n)
        for n in ("tributary._rill", "keystone._key", "keystone._skin")
    ),
    "Compile surface and search",
)
class Dovetail(unittest.TestCase):
    def test_legal_design_and_switch(self):
        from docking.keystone import dovetail
        from research.keystone import choose

        self.assertEqual(choose.SIMPLE, dovetail.SIMPLE)
        x = np.array([[0.4, 1.0], [0.8, 0.9], [0.2, 0.5]], dtype="f")
        m = dovetail.margin(
            x, ["area", "stress"], {"switch": -0.2, "area": 1.0, "stress": -0.5}
        )
        np.testing.assert_allclose(m, [0.0, 0.25, -0.15], atol=2e-7)
        with self.assertRaises(ValueError):
            dovetail.margin(x, ["a", "b"], {"switch": 0.1})

    def test_replay_jasper(self):
        from test_tributary import sample
        from docking.tributary import chemistry, observables, eddy
        from docking.rapids import cairn, sluice
        from docking.keystone import dovetail, sites, skin
        from research.quartz import jasper

        s = chemistry.prepare(*sample())
        pocket = s.native()
        raw = pocket.search(seed=17, breadth=24, rounds=2, limit=20, spacing=0.55)
        xyz = raw["xyz"]
        x = cairn.reduce_pairs(observables.measure(pocket, raw)[0])
        rng = np.random.default_rng(187)
        rank = rng.normal(scale=0.03, size=373)
        force = rng.normal(scale=0.02, size=306)
        ff = eddy.Field(s)
        g = sluice.Clearance(s)
        ref, old, columns = jasper.evaluate(s, pocket, xyz, x, rank, force, len(x))
        fixed, new, terms, ids, avg = dovetail.table(
            s, pocket, ff, g, xyz, x, rank, force
        )
        np.testing.assert_allclose(fixed, ref, atol=1.0e-9)
        self.assertEqual(len(ids), len(avg))
        self.assertEqual(len(terms), 249)
        np.testing.assert_allclose(
            new[:, :13], old[:, [columns.index(n) for n in terms[:13]]], atol=3.0e-6
        )
        np.testing.assert_allclose(new[:, 13:105], sites.measure(s, ref)[1])
        np.testing.assert_allclose(new[:, 105:], skin.measure(s, ref)[1])
        larger = np.column_stack((x, sites.measure(s, xyz)[1], skin.measure(s, xyz)[1]))
        v = np.r_[rank, np.zeros(236)]
        e = dovetail.table(s, pocket, ff, g, xyz, larger, v, force)
        np.testing.assert_allclose(e[0], fixed, atol=1.0e-9)


if __name__ == "__main__":
    unittest.main()
