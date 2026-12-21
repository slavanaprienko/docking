import unittest
import numpy as np
import torch
from .interface import Interface, rigid_step
from .neighbors import neighbors


class InterfaceTests(unittest.TestCase):
    def test_equivariance(self):
        rng = np.random.default_rng(1)
        torch.manual_seed(12)
        x = rng.normal(size=(4, 6, 3)) * 2
        protein = rng.normal(size=(30, 3)) * 4

        def run(x, p):
            e = neighbors(x, p, np.arange(30) % 10, ["ARG|NH1|N"] * 30)
            return m(
                s, lig, adj, torch.tensor(x[None]).float(), mask, torch.tensor(e[None])
            )

        m = Interface(32).eval()
        s = torch.randn(1, 4, 6, 222)
        lig = torch.randn(1, 6, 69)
        adj = torch.zeros(1, 6, 6)
        mask = torch.ones(1, 6, dtype=torch.bool)
        scores, atoms, delta = run(x, protein)
        b, c, d = run(x[:, :, [2, 0, 1]] + 3, protein[:, [2, 0, 1]] + 3)
        torch.testing.assert_close(scores, b)
        torch.testing.assert_close(atoms, c)
        torch.testing.assert_close(delta[:, :, :, [2, 0, 1]], d)
        (scores.sum() + atoms.sum() + delta.sum()).backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in m.parameters()))

    def test_cutoff(self):
        x = np.zeros((1, 1, 3))
        e = neighbors(x, [[0, 0, 3], [9, 0, 0]], [1, 0], ["SER|O|O", "ALA|CA|C"])
        self.assertEqual(e[0, 0, 0, 2], 96)
        self.assertFalse(e[0, 0, 1:].any())

    def test_rigid_bound(self):
        rng = np.random.default_rng(321)
        x = rng.normal(size=(5, 9, 3))
        z = rigid_step(x, 4 * rng.normal(size=x.shape))
        self.assertLessEqual(np.linalg.norm(z - x, axis=2).max(), 0.75)

        def distances(a):
            return np.linalg.norm(a[:, None] - a[:, :, None], axis=-1)

        np.testing.assert_allclose(distances(x), distances(z), atol=1e-10)
        np.testing.assert_allclose(rigid_step(x, np.full_like(x, 0.2)), x + 0.2)
