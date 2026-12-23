import unittest
import torch
from .verifier import Verifier


class VerifyTest(unittest.TestCase):
    def test_single_pose(self):
        torch.manual_seed(2)
        m = Verifier(width=24, heads=3, depth=2).eval()
        x = torch.randn(2, 4, 6, 222)
        lig = torch.randn(2, 6, 69)
        adj = torch.zeros(2, 6, 6)
        pos = torch.randn(2, 4, 6, 3)
        mask = torch.arange(6)[None, :] < torch.tensor([[4], [6]])
        y, a = m(x, lig, adj, pos, mask)
        self.assertEqual(y.shape, (2, 4, 3))
        self.assertEqual(a.shape, (2, 4, 6))
        x[0, :, 4:] = 100
        pos[0, :, 4:] = -100
        order = [1, 4, 3, 5, 2, 0]
        z, b = m(
            x[:, 1:2, order],
            lig[:, order],
            adj[:, order][:, :, order],
            pos[:, 1:2, order].flip(-1) + 4,
            mask[:, order],
        )
        torch.testing.assert_close(z, y[:, 1:2])
        torch.testing.assert_close(b, a[:, 1:2, order])
        (z.sum() + b.sum()).backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in m.parameters()))

    def test_batch_size(self):
        from .verifier import score_poses

        model = Verifier(width=24, heads=3, depth=1)
        row = dict(
            scalar=torch.randn(5, 6, 222),
            lig=torch.randn(6, 69),
            adj=torch.zeros(6, 6),
            pos=torch.randn(5, 6, 3),
        )
        with self.assertRaises(ValueError):
            score_poses(model, row)
        model.eval()
        torch.testing.assert_close(
            score_poses(model, row, 1), score_poses(model, row, 5), atol=1e-6, rtol=1e-5
        )
