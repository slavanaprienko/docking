import unittest
import torch
from torch.nn import functional as F
from .batch_rigid import place, sample


class BatchTest(unittest.TestCase):
    def test_interpolation_and_forces(self):
        torch.manual_seed(17)
        grid = torch.randn(5, 7, 7, 7, dtype=torch.double)
        x = (torch.randn(2, 8, 3, 3, dtype=torch.double) * 9).requires_grad_()
        idx = torch.tensor([[3, 1, 4], [1, 2, 0]])
        a = sample(grid, x, idx, 10.0)
        b = F.grid_sample(
            grid[None], (x / 10.0)[None], align_corners=True, padding_mode="border"
        )[0].permute(1, 2, 3, 0)
        b = b.gather(3, idx[:, None, :, None].expand(2, 8, 3, 1)).squeeze(-1)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(
            torch.autograd.grad(a.sum(), x)[0], torch.autograd.grad(b.sum(), x)[0]
        )

    def test_rigid_minimization(self):
        axis = torch.linspace(-10.0, 10.0, 33)
        grid = sum(a.square() for a in torch.meshgrid(axis, axis, axis, indexing="ij"))[
            None
        ]
        xyz = torch.tensor([[[-1.0, 0, 0], [1.0, 0, 0], [10.0, 10.0, 10.0]]])
        mask = torch.tensor([[True, True, False]])
        initial = torch.tensor([[[4.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]])
        e, p = place(grid, xyz, torch.zeros_like(mask, dtype=torch.long), mask, initial)
        self.assertLess(e.item(), 3.0)
        self.assertAlmostEqual(float((p[0, 0, 0] - p[0, 0, 1]).norm()), 2.0, places=5)
        self.assertTrue((p[0, 0, 2] == 0).all())


class ScreenTest(unittest.TestCase):
    def test_failed_slots_and_ties(self):
        from .screen_residual import reorder

        idx = [3, 2, 0]
        self.assertEqual(reorder(5, idx, [0.0, 0.0, 0.0]).tolist(), list(range(5)))
        self.assertEqual(
            reorder(5, idx, [2.0, 1.0, 0.0], alone=True).tolist(), [3, 1, 2, 0, 4]
        )
        with self.assertRaises(ValueError):
            reorder(5, [0, 0], [1.0, 2.0])

    def test_residual(self):
        from .screen_residual import residual
        import numpy as np

        mask = np.array([[True, False]] * 3)
        a = np.ones((3, 2, 5))
        a[:, 1, 1] = [4, 5, 6]
        x = residual(a, mask, [10, 11, 12])
        np.testing.assert_allclose(x, [-np.sqrt(1.5), 0, np.sqrt(1.5)])
