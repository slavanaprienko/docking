"""Synthetic checks of atom labeling, block moments and all branch budgets."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest
import numpy as np


@unittest.skipUnless(
    find_spec("docking.rapids._grotto")
    and find_spec("docking.keystone._key")
    and find_spec("docking.keystone._skin")
    and find_spec("docking.keystone._chime"),
    "Build the CPU feature modules",
)
class LocalEnergy(unittest.TestCase):
    def test_targets_respect_one_permutation(self):
        from research.keystone import tiles

        ref = np.array([[-3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        s = SimpleNamespace(
            symmetry=[[0, 1, 2], [2, 1, 0]], ligand=ref, protein=ref + 1.0
        )
        poses = np.stack([ref, ref[::-1], ref + 3.0, ref[[0, 1, 0]]])
        out = tiles.local(s, poses, ref)
        np.testing.assert_allclose(out[:2], 1.0, atol=1.0e-9)
        self.assertEqual(out[-1, :, 2].sum(), 2)
        self.assertEqual(out[2, :, 2].sum(), 0)
        np.testing.assert_allclose(out[-1, :, 0], out[-1, 0, 0])
        with self.assertRaises(ValueError):
            tiles.local(s, poses, ref[:2])

    def test_moments_are_atom_centered(self):
        from research.keystone import tiles, fresco

        rng = np.random.default_rng(101)
        types = np.array([0, 2, 2, 3])
        x = rng.normal(size=(35, len(types), 104))
        y = rng.uniform(size=(35, len(types), 4))
        a = tiles.statistics(x, types, y)
        b = tiles.statistics(x + rng.normal(size=(len(types), 104)), types, y)
        np.testing.assert_allclose(a, b, atol=1.0e-6)
        z = (x - x.mean(0)).reshape(-1, 104)
        np.testing.assert_allclose(a.sum(0)[:, :104], z.T @ z / len(z), atol=1.0e-6)
        for cfg, n in ((fresco.SIZES["compact"], 975), (fresco.SIZES["typed"], 1539)):
            result = fresco.fit(a.astype(float), *cfg)
            self.assertEqual(set(result), set(tiles.LABELS))
            self.assertEqual(result["atom"].size + 915, n)
            self.assertFalse(np.allclose(result["whole"], result["atom"]))

    def test_scoring_does_not_use_order(self):
        from docking.keystone import fresco

        rng = np.random.default_rng(123)
        x = rng.normal(size=(40, 7, 104))
        types = np.arange(7) % 6
        w = rng.normal(size=(6, 104))
        z = fresco.evaluate(fresco.centered(x), types, w)
        alt = fresco.evaluate(fresco.centered(x[::-1, ::-1]), types[::-1], w)
        for mode in ("linear", "robust", "weak"):
            np.testing.assert_allclose(
                fresco.summary(z, mode), fresco.summary(alt, mode)[::-1], atol=1.0e-10
            )
        self.assertTrue(np.isfinite(fresco.scale(np.zeros(4))).all())


if __name__ == "__main__":
    unittest.main()
