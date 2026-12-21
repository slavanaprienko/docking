"""Run with the native refiner, pinned CPU dependencies and PyTorch installed."""

import unittest

import numpy as np
import torch

from fixed_dock.refine import physics
from fixed_dock.refine.physics import test_physics as fixture
from .geometry import Pocket


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.PhysicsTest.setUpClass()
        cls.data = physics.encode(
            fixture.RECEPTOR,
            fixture.LIGAND,
            fixture.PhysicsTest.names,
            fixture.PhysicsTest.xyz,
            native=fixture.PhysicsTest.library,
            chain="A",
        )

    def test_double(self):
        p = Pocket(self.data, device="cpu", dtype=torch.float64)
        x = torch.tensor(self.data.ligand)
        np.testing.assert_allclose(
            p.features(x, batch_size=1).numpy(),
            self.data.matrix(),
            rtol=1e-10,
            atol=1e-10,
        )

    def test_gradient(self):
        p = Pocket(self.data, device="cpu", dtype=torch.float64)
        x = torch.tensor(self.data.ligand, requires_grad=True)
        w = torch.linspace(-1, 1, 890, dtype=x.dtype)
        (grad,) = torch.autograd.grad((p.features(x) @ w).sum(), x)
        self.assertTrue(torch.isfinite(grad).all())
        delta = np.zeros_like(self.data.ligand)
        delta[..., :6] = np.random.default_rng(31).normal(size=delta[..., :6].shape)

        def reference(step):
            features = physics.compute(
                self.data.protein,
                self.data.ligand + delta * step,
                self.data.p_types,
                self.data.l_types,
                self.data.residues,
                native=fixture.PhysicsTest.library,
            )
            return (features @ w.numpy()).sum()

        eps = 1e-5
        np.testing.assert_allclose(
            (grad.numpy() * delta).sum(),
            (reference(eps) - reference(-eps)) / (2 * eps),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_float(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
        for device in devices:
            with self.subTest(device=device):
                p = Pocket(self.data, device=device)
                x = torch.tensor(
                    self.data.ligand,
                    device=device,
                    dtype=torch.float32,
                    requires_grad=True,
                )
                y = p.features(x)
                np.testing.assert_allclose(
                    y.detach().cpu().numpy(), self.data.matrix(), atol=2e-4, rtol=1e-4
                )
                y.sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_proposals(self):
        from fixed_dock.refine.precision import coefficients
        from .refinement import proposals

        coeff = coefficients(fixture.ROOT / "benchmarks/weights/refinement")
        for device in ("cpu", "cuda", "mps"):
            if device == "cuda" and not torch.cuda.is_available():
                continue
            if device == "mps" and not torch.backends.mps.is_available():
                continue
            with self.subTest(device=device):
                start, final, xyz = proposals(self.data, coeff, steps=3, device=device)
                self.assertTrue((final >= start).all().item())
                self.assertTrue((final > start).any().item())
                old = torch.tensor(self.data.ligand[..., :3], dtype=torch.float32)
                new = xyz.cpu()
                self.assertTrue(
                    ((old - new).square().sum(-1).mean(-1) <= 0.85**2).all()
                )
                torch.testing.assert_close(
                    torch.cdist(old, old), torch.cdist(new, new), atol=1e-5, rtol=1e-5
                )
                native = self.data.with_poses(new.numpy()).matrix() @ coeff
                native *= np.sqrt(25 / len(self.data.names))
                np.testing.assert_allclose(
                    final.cpu().numpy(), native, atol=1e-4, rtol=1e-4
                )
