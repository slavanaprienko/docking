"""Small synthetic controls for enclosure, polar competition, folds and budgets."""

from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(
    find_spec("docking.keystone._trellis") and find_spec("docking.keystone._key"),
    "Build Trellis and Key first",
)
class Trellis(unittest.TestCase):
    def test_rigid_frame_and_batch(self):
        from test_tributary import sample
        from docking.tributary import chemistry
        from docking.keystone import trellis

        s = chemistry.prepare(*sample())
        x = s.ligand[:, :3]
        xyz = np.stack([x, x + 0.12, x[::-1]])
        terms, raw = trellis.measure(s, xyz)
        self.assertEqual(len(set(terms)), 84)
        self.assertEqual(raw.shape, (3, 84))
        shift = np.array([0.2, 3.0, -1.7])
        s.box[0] = s.box[0, [2, 0, 1]] + shift
        s.protein[:, :3] = s.protein[:, [2, 0, 1]] + shift
        _, transformed = trellis.measure(s, xyz[::-1, :, [2, 0, 1]] + shift)
        np.testing.assert_allclose(raw, transformed[::-1], rtol=3e-6, atol=1.0e-6)

    def test_contact_capacity(self):
        from docking.tributary.chemistry import K
        from docking.keystone import _trellis as m

        box = np.array([[0.0, 0.0, 0.0], [18.0, 18.0, 18.0]])
        ligand = np.array([[K["O"], 0, 0, 1, -0.4]])
        rec = np.array(
            [
                [a, b, 0.0, K["NH"], 0, 1, i, 0]
                for i, (a, b) in enumerate(
                    [(2.89, 0.0), (-2.89, 0.0), (0.0, 2.89), (0.0, -2.89)]
                )
            ]
        )
        xyz = np.zeros((1, 1, 3))

        def check(wall):
            x = m.measure(box, wall, ligand, [[]], [], xyz)[0]
            return dict(zip(m.names(), x, strict=True))

        a, b, c = check(rec), check(rec[::-1]), check(rec[:1])
        self.assertGreater(a["bond.raw"], 1.0)
        self.assertAlmostEqual(a["bond.unsaturated"], 1.0)
        self.assertAlmostEqual(
            a["bond.raw"] - a["bond.unsaturated"], a["bond.competing"]
        )
        self.assertEqual(a["brace.distinct"], 0.0)
        self.assertGreater(a["brace.shared"], 0.0)
        self.assertGreater(a["cage.opposed"], c["cage.opposed"])
        for k in a:
            self.assertAlmostEqual(a[k], b[k])
        with self.assertRaises(ValueError):
            m.measure(box, rec, ligand, [[1]], [], xyz)
        with self.assertRaises(ValueError):
            m.measure(box, rec, ligand, [[]], [], xyz + np.nan)
        with self.assertRaises(ValueError):
            m.measure(box, rec, ligand, [[]], [[0, 1]], xyz)

    @unittest.skipUnless(find_spec("docking.keystone._chime"), "Build Chime")
    def test_terms_and_energy_sizes(self):
        from research.keystone import arbor, leeward
        from docking.keystone import _trellis

        variants = arbor.variants(_trellis.names())
        self.assertEqual(variants["control"]["parameters"], 915)
        self.assertEqual(variants["network"]["parameters"], 947)
        self.assertEqual(variants["full"]["parameters"], 999)
        self.assertEqual(variants["bond"]["parameters"], 931)
        self.assertEqual(
            set(variants["replace"]["columns"]) & set(leeward.OFFSET), set()
        )
        for v in variants.values():
            self.assertEqual(v["parameters"], 306 + len(set(v["columns"])))
        rank = np.ones(609)
        changed = leeward.models(rank, 0.0)
        self.assertEqual(np.flatnonzero(changed != rank).tolist(), list(leeward.OFFSET))
        self.assertTrue((rank == 1.0).all())

    @unittest.skipUnless(find_spec("docking.keystone._skin"), "Build Skin")
    def test_zeroed_extension_recovers_dovetail(self):
        from docking.keystone import studio, trellis, dovetail, graft
        from docking.tributary import chemistry, eddy
        from docking.rapids import sluice
        from test_tributary import sample

        s = chemistry.prepare(*sample())
        opt = dict(studio.SHORT, breadth=8, rounds=2, limit=6)
        xyz, x, _, _ = studio.candidates(
            s, {"input": s.ligand[:, :3]}, {"a": ("input", opt)}
        )
        args = (s, s.native(), eddy.Field(s), sluice.Clearance(s), xyz)
        rank = np.linspace(0.03, -0.01, 609)
        force = np.zeros(306)
        old, v, terms, _, _ = dovetail.table(*args, x, rank, force)
        columns, z = trellis.measure(s, xyz)
        fixed, q, n = graft.table(
            *args, np.column_stack([x, z]), np.pad(rank, (0, 84)), force
        )
        self.assertEqual(n[: len(terms) + 84], terms + columns)
        np.testing.assert_allclose(v, q[:, : len(terms)], atol=1e-5)
        np.testing.assert_allclose(old, fixed, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
