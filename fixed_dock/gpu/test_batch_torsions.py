"""Check batched torsion gradients against root-first reference autograd."""

import unittest
import numpy as np
from rdkit import Chem
import torch
from .torsions import Torsions
from .batch_torsions import rotate, internal


class RotationTest(unittest.TestCase):
    def test_gradients(self):
        torch.manual_seed(914)
        refs = [
            Torsions(Chem.MolFromSmiles(s), device="cpu")
            for s in ("CCCC(CC)CCCCO", "CCCC", "c1ccccc1")
        ]
        k = max(t.count for t in refs)
        n = max(t.atom_count for t in refs)
        b = torch.zeros((3, k, 2), dtype=torch.long)
        m = torch.zeros((3, k, n), dtype=torch.double)
        x = torch.randn(3, n, 3, dtype=torch.double)
        a = torch.randn(3, 5, k, dtype=torch.double, requires_grad=True)
        expected = x[:, None].expand(-1, 5, -1, -1).clone()
        for i, t in enumerate(refs):
            if not t.count:
                continue
            b[i, : t.count] = torch.tensor(t.bonds)
            m[i, : t.count, : t.atom_count] = t._masks
            expected[i, :, : t.atom_count] = t.apply(
                expected[i, :, : t.atom_count].clone(), a[i, :, : t.count]
            )
        actual = rotate(x, a, b, m)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, a, grad)[0],
            torch.autograd.grad(expected, a, grad)[0],
        )

    def test_clash(self):
        x = torch.tensor([[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]], requires_grad=True)
        lim = torch.tensor([[[0.0, 2.0], [0.0, 0.0]]])
        loss = internal(x, lim)
        self.assertAlmostEqual(float(loss.item()), 4.0)
        loss.sum().backward()
        np.testing.assert_allclose(x.grad.numpy()[0, 0, :, 0], [8, -8])
