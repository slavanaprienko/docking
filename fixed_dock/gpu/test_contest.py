"""Equivariance, padding and optimization checks for the pose contest."""

import unittest

import torch

from fixed_dock.gpu.contest import Contest


class ContestTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(212)
        self.model = Contest(width=32)
        b, k, a = 2, 24, 9
        s = torch.randn(b, k, a, 222)
        lig = torch.randn(b, a, 69)
        adj = torch.eye(a).roll(1, 0) + torch.eye(a).roll(-1, 0)
        adj = adj.expand(b, a, a) / 2
        pos = torch.randn(b, k, a, 3) * 4
        mask = torch.ones(b, a, dtype=torch.bool)
        self.inputs = (s, lig, adj, pos, mask)

    def test_permutations(self):
        s, lig, adj, pos, mask = self.inputs
        p = torch.randperm(s.shape[1])
        a = torch.randperm(s.shape[2])
        with torch.no_grad():
            logits, local = self.model(*self.inputs)
            actual, atoms = self.model(s[:, p][:, :, a], lig[:, a], adj[:, a][:, :, a], pos[:, p][:, :, a], mask[:, a])
        torch.testing.assert_close(actual, logits[:, p], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(atoms, local[:, p][:, :, a], atol=1e-6, rtol=1e-5)

    def test_rigid_transformation(self):
        s, lig, adj, pos, mask = self.inputs
        q, _ = torch.linalg.qr(torch.randn(3, 3))
        q[:, -1] *= torch.linalg.det(q)
        transformed = pos @ q + torch.randn(3) * 10
        with torch.no_grad():
            expected = self.model(*self.inputs)
            actual = self.model(s, lig, adj, transformed, mask)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)

    def test_padding(self):
        s, lig, adj, pos, mask = self.inputs
        b, k, a = s.shape[:3]
        extra = 5
        padded = (
            torch.cat((s, torch.randn(b, k, extra, 222)), 2),
            torch.cat((lig, torch.randn(b, extra, 69)), 1),
            torch.nn.functional.pad(adj, (0, extra, 0, extra), value=1),
            torch.cat((pos, torch.randn(b, k, extra, 3)), 2),
            torch.nn.functional.pad(mask, (0, extra), value=False),
        )
        with torch.no_grad():
            expected, local = self.model(*self.inputs)
            actual, atoms = self.model(*padded)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(atoms[..., :a], local, atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.all(atoms[..., a:] == 0))

    def test_gradients(self):
        s, lig, adj, pos, mask = self.inputs
        s.requires_grad_()
        pos.requires_grad_()
        logits, local = self.model(s, lig, adj, pos, mask)
        self.assertEqual(logits.shape, (2, 24))
        self.assertEqual(local.shape, (2, 24, 9))
        loss = logits.square().mean() + local.square().mean()
        loss.backward()
        for parameter in (*self.model.parameters(), s, pos):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)


class SpatialTest(ContestTest):
    def setUp(self):
        from .spatial import SpatialContest

        super().setUp()
        self.model = SpatialContest(width=32).eval()


if __name__ == "__main__":
    unittest.main()
