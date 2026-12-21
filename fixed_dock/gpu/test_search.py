"""Small synthetic paired CPU/CUDA search checks."""

import unittest
from types import SimpleNamespace
import numpy as np
import torch
from rdkit import Chem
from .search import search


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.mol = Chem.MolFromSmiles("CCCC")
        p = np.zeros((2, 11))
        p[:, 0] = [-4, 4]
        p[:, 6:8] = [1.6, 1.0]
        ligand = np.zeros((1, 4, 11))
        ligand[0, :, :3] = [[0, 0, 0], [1, 1, 0], [2, 1, 1], [3, 2, 1]]
        ligand[:, :, 6:8] = [1.6, 1.0]
        self.enc = SimpleNamespace(
            protein=p, ligand=ligand, p_types=np.zeros(2, dtype=int)
        )

    def dock(self, device, steps):
        return search(
            self.mol,
            self.enc,
            [0, 0, 0],
            device=device,
            starts=16,
            steps=steps,
            n=17,
            keep=4,
            radius=6,
        )

    def test_optimization(self):
        initial, _ = self.dock("cpu", 0)
        energies, poses = self.dock("cpu", 8)
        self.assertLess(energies[0], initial[0])
        self.assertTrue(torch.all(energies[1:] >= energies[:-1]))
        torch.testing.assert_close(
            poses.diff(dim=1).norm(dim=2), torch.full_like(poses[:, 1:, 0], 2**0.5)
        )
        self.assertTrue(torch.all(torch.pdist(poses.flatten(1)) >= 2))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_gpu(self):
        for cpu, gpu in zip(self.dock("cpu", 3), self.dock("cuda", 3)):
            torch.testing.assert_close(cpu, gpu.cpu(), atol=1e-4, rtol=1e-4)

    def test_order(self):
        for a in self.mol.GetAtoms():
            a.SetProp("ccd_name", str(a.GetIdx()))
        self.enc.names = ("1", "0", "2", "3")
        with self.assertRaises(ValueError):
            self.dock("cpu", 0)

    def test_cache(self):
        from .search import PocketGrid, _fields

        cache = PocketGrid(capacity=2)

        def check(center):
            arg = (self.enc, torch.tensor(center, dtype=torch.float32), 6, 11)
            ref = _fields(*arg)
            got = _fields(*arg, cache)
            for a, b in zip(ref, got):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

        check([0, 0, 0])
        check([0, 0, 0])
        self.enc.ligand[0, 1, 6] = 1.2
        check([0, 0, 0])
        self.enc.ligand[0, 1, 6] = 1.4
        check([0, 0, 0])
        check([1, 0, 0])
        self.enc.protein[0, 0] += 1
        check([1, 0, 0])
        self.enc.p_types[1] = 7
        check([1, 0, 0])

    def test_direct_lookup(self):
        self.enc.ligand[0, 1, 6] = 1.45
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:

            def run(**kw):
                return search(
                    self.mol,
                    self.enc,
                    [0, 0, 0],
                    device=device,
                    starts=16,
                    steps=12,
                    n=17,
                    keep=4,
                    radius=6,
                    **kw,
                )

            ref = run()
            for capture in [True, False] if device == "cuda" else [False]:
                for a, b in zip(ref, run(direct=True, capture=capture)):
                    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_learned_field(self):
        from .search import PocketGrid
        from unittest.mock import patch
        from .shells import field

        weights = np.zeros((3, 10, 10, 9))
        self.enc.l_types = np.arange(4)
        cache = PocketGrid()

        def run(**kw):
            return search(
                self.mol,
                self.enc,
                [0, 0, 0],
                device="cpu",
                starts=16,
                steps=4,
                n=17,
                keep=4,
                radius=6,
                **kw,
            )

        ref = run()
        with patch("fixed_dock.gpu.shells.field", wraps=field) as build:

            def cached():
                return run(shell_weights=weights, cache=cache, direct=True)

            torch.testing.assert_close(ref, cached())
            cached()
            self.assertEqual(build.call_count, 1)
            weights[0, 2, 0, :] = np.linspace(5, 0, 9)
            changed = cached()
            self.assertFalse(torch.equal(ref[0], changed[0]))
            self.enc.p_types[0] = 2
            second = cached()
            self.assertEqual(build.call_count, 3)
            torch.testing.assert_close(second, run(shell_weights=weights))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_guided_graph(self):
        self.enc.l_types = np.arange(4)
        weights = np.random.default_rng(20).normal(0, 0.05, (3, 10, 10, 9))

        def run(device, capture=False):
            return search(
                self.mol,
                self.enc,
                [0, 0, 0],
                device=device,
                steps=8,
                starts=16,
                keep=4,
                n=17,
                radius=6,
                direct=True,
                capture=capture,
                shell_weights=weights,
            )

        ref = run("cuda")
        for expected, captured, cpu in zip(ref, run("cuda", True), run("cpu")):
            torch.testing.assert_close(expected, captured)
            torch.testing.assert_close(expected.cpu(), cpu, rtol=1.0e-4, atol=1.0e-4)
