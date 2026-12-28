"""Synthetic checks only. The frozen training library is verified separately."""

from importlib.util import find_spec
import unittest
import numpy as np

NATIVE = find_spec("docking.keystone._key") is not None


@unittest.skipUnless(NATIVE, "Build with python -m docking.keystone.build")
class Charges(unittest.TestCase):
    def test_finite_queries_and_rigid_transform(self):
        from docking.tributary import chemistry
        from docking.keystone import sites
        from test_tributary import sample

        sys = chemistry.prepare(*sample())
        q = sites.types(sys)
        self.assertAlmostEqual(
            sum(q[:, 4]), sum(a.GetFormalCharge() for a in sys.mol.GetAtoms())
        )
        x = sys.ligand[:, :3]
        xyz = np.stack([x, x + 0.45])
        names, f = sites.measure(sys, xyz)
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(92, len(names))
        R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
        shift = np.array([5.0, -6.0, 11.0])
        sys.protein[:, :3] = sys.protein[:, :3] @ R + shift
        _, after = sites.measure(sys, (xyz @ R + shift)[::-1])
        np.testing.assert_allclose(f, after[::-1], atol=2e-6, rtol=2e-6)
        self.assertFalse(np.allclose(f[0], f[1]))

    def test_hydrogen_direction_over_distance(self):
        from docking.keystone import _key
        from docking.tributary.chemistry import K

        # A planar donor with both neighbors behind the donor plane.
        r = np.array(
            [
                [0, 0, 0, K["NH"], 0, 1, 0, 0],
                [-0.7, -1.2, 0, K["C"], 0, 1, 0, 0],
                [-0.7, 1.2, 0, K["C"], 0, 1, 0, 0],
            ]
        )
        ligand = np.array([[K["O"], 0, 0, 1, -0.3]])
        p = np.array([[[2.92, 0, 0]], [[0, 0, 2.92]], [[-2.92, 0, 0]]])
        a = _key.measure(r, ligand, [[]], p)
        names = _key.names()
        self.assertTrue(np.allclose(a[:, names.index("polar.radial")], 1.0))
        score = a[:, names.index("polar.directed")]
        self.assertGreater(score[0], 0.5)
        self.assertLess(max(score[1:]), 0.02)
        np.testing.assert_allclose(
            a[:, names.index("response.adjustment")], 0, atol=1.0e-9
        )
        with self.assertRaises(ValueError):
            _key.measure(r, ligand, [[1]], p)
        with self.assertRaises(ValueError):
            _key.measure(r, ligand, [[]], p * np.nan)

    def test_side_chain_relief_and_absent_ligand(self):
        from docking.keystone import _key
        from docking.tributary.chemistry import K

        r = np.array(
            [
                [0, 0, 0, K["C"], 15, 1, 0, 0],
                [1.5, 0, 0, K["C"], 15, 0, 0, 0],
                [1.98, 1.4, 0, K["OH"], 15, 0, 0, 0],
            ]
        )
        p = np.array([[[1.98, 1.4, 2.37]], [[20.0, 20.0, 20.0]]])
        x = _key.measure(r, np.array([[K["C"], 0, 0, 0, 0]]), [[]], p)
        names = _key.names()
        self.assertGreater(x[0, names.index("response.relief")], 0.0)
        self.assertLess(x[0, names.index("response.adjustment")], 0.0)
        self.assertAlmostEqual(x[1, names.index("response.adjustment")], 0.0)


@unittest.skipUnless(find_spec("scipy"), "Requires SciPy")
class Nested(unittest.TestCase):
    def test_split_exactness_and_score_masking(self):
        from types import SimpleNamespace
        from research.keystone.vault import Tables
        from research.keystone import choose

        # Two entries per outer fold, with a single fitting list for each.
        ids = list("abcde")
        case = np.array([0, 1, 1, 2, 2, 3, 3, 4, 4, 0])
        held = np.arange(0, 10, 2)
        design = np.tile(np.array([[0, 0.8], [1, 0.8], [0, 0.8], [-1, 0.8]]), (5, 1))
        b = Tables(
            [choose.SUPPORT, "move.gap"],
            design,
            np.tile([2.1, 1.0], 10),
            np.repeat(np.arange(1, 6), 2),
            case,
            np.arange(0, 20, 2),
            np.full(10, 2),
            np.tile([True, False], 5),
            held,
            np.tile([False, True], 5),
            np.tile([False, True], 5),
            np.ones(5),
            np.full(5, "cross"),
            np.arange(5),
            {},
        )
        kit = SimpleNamespace(
            ids=ids, folds=[([ids[(i + 1) % 5]], [v]) for i, v in enumerate(ids)]
        )
        for how in ("ridge", "inside", "duel", "pair", "smooth"):
            fit, check = b.fitting(kit, 1)
            tx = choose.Trial("simple", how, 0.1)
            terms = [choose.SUPPORT]
            before = choose.choose(b, check, tx, terms, np.array([0, 1]))
            b.labels[:2] = [0.99, 10.0]
            after = choose.choose(b, check, tx, terms, np.array([0, 1]))
            np.testing.assert_array_equal(before, after)
            self.assertEqual(after[0], 1)
        kit.folds[0] = ([ids[0]], [ids[0]])
        with self.assertRaises(ValueError):
            b.fitting(kit, 1)

    def test_logistic_fit(self):
        from research.keystone.choose import logistic

        z = np.linspace(-2.0, 2.0, 100)
        c = logistic(
            np.column_stack((np.ones(len(z)), z)),
            (z > 0).astype(float),
            np.ones_like(z),
            np.array([0.01, 0.05]),
        )
        self.assertAlmostEqual(c[0], 0, places=8)
        self.assertGreater(c[1], 1)


if __name__ == "__main__":
    unittest.main()
