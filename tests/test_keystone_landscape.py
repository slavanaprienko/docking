"""Test local physical probes, receptor-facing integration and repeated verdicts."""

from importlib.util import find_spec
import unittest
import numpy as np


class Reuse(unittest.TestCase):
    def test_exact_aliases_only(self):
        from research.keystone.reprise import routing

        a = np.arange(12, dtype=float).reshape(4, 3)
        b = a + 1e-10
        r, work = routing([a, b, b], {"control": a}, ["same", "other", "copy"])
        self.assertEqual(r, {"same": "control", "other": "other", "copy": "other"})
        self.assertEqual(work, [("other", 1)])
        with self.assertRaises(ValueError):
            routing([a], {"bad": a}, ["bad"])


@unittest.skipUnless(
    find_spec("docking.keystone._key") and find_spec("docking.keystone._skin"),
    "Build surface kernels",
)
class Response(unittest.TestCase):
    def test_rigid_offsets(self):
        from docking.keystone import resonance

        x = np.random.default_rng(101).normal(size=(12, 3))
        pts = resonance.probes(x)
        self.assertEqual(pts.shape, (13, 12, 3))
        d = np.linalg.norm(pts[:, :, None] - pts[:, None], axis=-1)
        np.testing.assert_allclose(d - d[0], 0, atol=1e-10)
        np.testing.assert_allclose(pts[1:7].mean(0), x, atol=1e-10)
        v = np.zeros((2, 13, 1))
        v[:, 1:] = -1.0
        y = resonance.differences(v)
        np.testing.assert_allclose(y[0, :8], [-1, -1, 0, 0, -1, -1, 0, 0])


@unittest.skipUnless(find_spec("docking.keystone._intaglio"), "Build Intaglio")
class Intaglio(unittest.TestCase):
    def test_area_and_rigid_motion(self):
        from docking.keystone import _intaglio
        from docking.tributary.chemistry import K

        r = np.array(
            [
                [0, 0, 0, K["NH"], 0, 1, 0, 0],
                [-1.4, 0.2, 0, 0, 0, 1, 0, 0],
                [-1.1, 1.58, 0.42, 0, 0, 0, 0, 0],
                [-1.3, 2.11, -0.98, 0, 0, 0, 0, 0],
            ],
            float,
        )
        spec = np.array([[K["O"], 0, 0, 1, -0.25]], float)
        pts = np.array([[[2.88, 0.0, 0.0]], [[20.0, 0.0, 0.0]], [[3.55, 0.1, 0.3]]])
        names = _intaglio.names()
        self.assertEqual(len(set(names)), 84)
        x = _intaglio.measure(r, spec, pts)
        self.assertGreater(x[0, names.index("intaglio.facing.donor")], 0.0)
        np.testing.assert_array_equal(x[1], 0.0)
        np.testing.assert_array_equal(_intaglio.measure(r, spec, pts[:1]), x[:1])
        q = np.linalg.qr(np.random.default_rng(13).normal(size=(3, 3)))[0]
        q[:, 0] *= np.linalg.det(q)
        r[:, :3] = r[:, :3] @ q + 9
        np.testing.assert_allclose(
            x, _intaglio.measure(r, spec, pts[::-1] @ q + 9)[::-1], atol=1e-9
        )
        with self.assertRaises(ValueError):
            _intaglio.measure(r, spec, pts * np.nan)
        with self.assertRaises(ValueError):
            _intaglio.measure(r, spec, pts[:, 0])


if __name__ == "__main__":
    unittest.main()
