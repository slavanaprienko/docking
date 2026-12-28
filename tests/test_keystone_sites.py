"""Check receptor access and conformer controls with a synthetic pocket."""

from importlib.util import find_spec
import unittest
import numpy as np


@unittest.skipUnless(find_spec("docking.keystone._lagoon"), "Build Lagoon first")
class Water(unittest.TestCase):
    def test_no_experimental_water_required(self):
        from test_tributary import sample
        from docking.tributary import chemistry
        from docking.keystone import lagoon

        s = chemistry.prepare(*sample())
        placed = s.ligand[:, :3]
        xyz = np.stack([placed, placed + 30.0])
        fields, x = lagoon.measure(s, xyz)
        self.assertEqual(len(fields), 150)
        self.assertEqual(len(fields), len(set(fields)))
        self.assertGreater(x[0, fields.index("lagoon.shield.flux")], 0.0)
        np.testing.assert_array_equal(x[1], 0.0)
        s.protein[:, :3] = s.protein[:, [1, 2, 0]] + np.array([2.0, 3.0, 4.0])
        s.box[0] = s.box[0, [1, 2, 0]] + np.array([2.0, 3.0, 4.0])
        _, rot = lagoon.measure(s, xyz[::-1, :, [1, 2, 0]] + np.array([2.0, 3.0, 4.0]))
        np.testing.assert_allclose(x, rot[::-1], atol=2.0e-5, rtol=2.0e-5)

    def test_chemistry_and_occlusion(self):
        from docking.tributary.chemistry import K
        from docking.keystone import _lagoon

        box = np.array([[0.0, 0.0, 0.0], [20.0, 20.0, 20.0]])
        r = np.array([[0.0, 0.0, 0.0, K["NH"], 0, 1, 1, 0]])
        a = np.array([[K["O"], 0, 0, 1, -0.3]])
        xyz = np.array([[[2.95, 0.0, 0.0]]])
        names = _lagoon.names()

        def get(q):
            return _lagoon.measure(box, q, a, xyz)[
                0, names.index("lagoon.shield.match")
            ]

        self.assertGreater(get(r), 0.0)
        r[0, 3] = K["O"]
        self.assertAlmostEqual(get(r), 0.0)
        with self.assertRaises(ValueError):
            _lagoon.measure(-box, r, a, xyz)


class Fragment(unittest.TestCase):
    def test_rigid_distances_survive_rotation(self):
        from test_tributary import sample
        from docking.tributary import chemistry, eddy
        from docking.keystone import origami

        s = chemistry.prepare(*sample())
        x = s.ligand[:, :3]
        y = eddy.move(x, s.hinges, np.full(6 + len(s.hinges), 0.5))
        locked = origami.locked(s)
        np.testing.assert_allclose(
            origami.fixed_distances(x, locked),
            origami.fixed_distances(y, locked),
            atol=1.0e-8,
        )
        conformers, stats = origami.choose(s)
        self.assertTrue(stats["polished"])
        self.assertEqual(set(conformers), {"input", "folio", "polish", "spare"})
        for pts in conformers.values():
            np.testing.assert_allclose(pts.mean(0), 0.0, atol=1e-9)
            np.testing.assert_array_equal(
                origami.with_positions(s, pts).ligand[:, 3], s.ligand[:, 3]
            )


if __name__ == "__main__":
    unittest.main()
