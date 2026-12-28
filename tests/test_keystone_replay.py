"""Prediction-only input and physical evaluation equivalence checks."""

import unittest
from importlib.util import find_spec
import numpy as np


class Reuse(unittest.TestCase):
    def test_changed_pose_alias_rejected(self):
        from research.keystone.splice import separate

        x = np.arange(60, dtype=float).reshape(4, 5, 3)
        x[2] = x[0]
        self.assertEqual(separate(x, x[0], [0, 1, 0, 3]), [("1", 1), ("3", 3)])
        with self.assertRaises(ValueError):
            separate(x, x[0], [0, 0, 0, 3])
        with self.assertRaises(ValueError):
            separate(x, x[0] + 1.0e-8, [0, 1, 0, 3])
        with self.assertRaises(ValueError):
            separate(x, x[0], [0, 1, 0, 9])


@unittest.skipUnless(
    find_spec("docking.keystone._skin") and find_spec("docking.keystone._key"),
    "Build the Keystone extensions",
)
class Runner(unittest.TestCase):
    def test_input_contract(self):
        from docking.keystone.lantern import decode

        record = dict(
            score=[0.1, 0.3],
            columns=[1, 372],
            force=[0.15] * 306,
            branches=["first", "reach"],
            selector={},
        )
        _, w, f, _ = decode(record)
        self.assertEqual(w.shape, (373,))
        self.assertEqual(np.count_nonzero(w), 2)
        self.assertEqual(f.shape, (306,))
        for bad in (
            dict(columns=[1, 1]),
            dict(columns=[372, 1]),
            dict(score=[0.1, np.nan]),
            dict(force=[]),
            dict(branches=["reach", "reach"]),
            dict(group=12),
            dict(selector={"switch": 1}),
            dict(columns=[1, 689]),
        ):
            with self.assertRaises(ValueError):
                decode({**record, **bad})

    def test_short_form_replays(self):
        from test_tributary import sample
        from docking.keystone import lantern
        from docking.rapids import cairn, ford, sluice, wick
        from docking.tributary import chemistry, observables, eddy

        s = chemistry.prepare(*sample())
        rng = np.random.default_rng(42)
        v = rng.normal(size=373) * 0.001
        force = np.zeros(306)
        m = dict(
            score=v.tolist(),
            columns=list(range(373)),
            force=force.tolist(),
            branches=["first"],
            selector={},
        )
        a = lantern.calculate(s, m)
        pocket = s.native()
        p = pocket.search(**lantern.studio.SHORT)
        scores = cairn.reduce_pairs(observables.measure(pocket, p)[0]) @ v
        modes = ford.Modes.select(s, p["xyz"], scores)
        mean = modes.mean(s, int(np.argmax(modes.expected(1.05, 2.5))), 1.25, 2.0)
        g = sluice.Clearance(s)
        baseline = wick.ease(s, g.retract(eddy.Field(s).step(mean, force, 1.0), 0.8), g)
        np.testing.assert_allclose(a, baseline, rtol=0.0, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
