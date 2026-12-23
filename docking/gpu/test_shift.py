import unittest

import torch
from .shift import Shift, perturb


class ShiftTests(unittest.TestCase):
    def test_symmetry_target(self):
        torch.manual_seed(711)
        x = torch.randn(2, 24, 7, 3)
        reference = torch.randn(2, 1, 7, 3)
        choices = torch.stack([reference, reference.flip(2)], dim=2)

        def best(z):
            diff = choices - z.unsqueeze(2)
            rms = diff.square().sum(-1).mean(-1).sqrt()
            idx = rms.argmin(-1)
            return diff[torch.arange(2)[:, None], torch.arange(24), idx], rms.amin(-1)

        delta, rms = best(x)
        shifted, values = perturb(
            x,
            delta,
            rms,
            torch.ones(2, 7, dtype=torch.bool),
            torch.Generator().manual_seed(22),
        )
        torch.testing.assert_close(values, best(shifted)[1])
        movement = (shifted - x).norm(dim=-1)
        self.assertTrue(((movement[:, :, 0] > 0).sum(-1) == 12).all())
        self.assertLessEqual(movement.max().item(), 4.0)
        torch.testing.assert_close(shifted - shifted[:, :, :1], x - x[:, :, :1])

    def test_frame_padding_and_order(self):
        torch.manual_seed(14)
        net = Shift(32).eval()
        lig = torch.randn(1, 6, 69)
        adj = torch.rand(1, 6, 6)
        pos = torch.randn(1, 5, 6, 3)
        mask = torch.tensor([[True] * 5 + [False]])
        protein = torch.randn(1, 32, 5)
        protein[..., 3:] = 1
        protein[:, 24:, 3:] = 0
        y = net(lig, adj, pos, mask, protein)
        p = protein[:, :24].clone()
        p[..., :3] = p[..., :3].flip(-1) + 5
        order = [3, 1, 0, 2, 4]
        z = net(
            lig[:, :5], adj[:, :5, :5], pos[:, order, :5].flip(-1) + 5, mask[:, :5], p
        )
        torch.testing.assert_close(z, y[:, order], atol=1e-5, rtol=1e-5)
        z.sum().backward()
        self.assertTrue(all(param.grad.isfinite().all() for param in net.parameters()))

    def test_translation_derivative(self):
        from .shift import translation_gradient, score
        import numpy as np

        torch.manual_seed(342)
        model = Shift(32).eval()
        row = dict(lig=torch.randn(5, 69), adj=torch.eye(5), pos=torch.randn(4, 5, 3))
        p = torch.randn(12, 5)
        p[:, 3:] = 1
        gradient = translation_gradient(model, row, p, 1)
        delta = torch.tensor([0.001, -0.002, 0.003])

        def shifted(d):
            x = row["pos"].clone()
            x[1] += d
            return score(model, dict(row, pos=x), p)[1]

        predicted = gradient @ delta.numpy()
        observed = (shifted(delta) - shifted(-delta)) / 2
        np.testing.assert_allclose(predicted, observed, atol=2e-6, rtol=0.01)
