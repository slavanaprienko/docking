import unittest

import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from .torsions import Torsions


def _ligand(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=71) != 0:
        raise RuntimeError("Failed to embed test ligand")
    mol = Chem.RemoveHs(mol)
    xyz = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float64)
    return mol, xyz[None]


class TorsionTests(unittest.TestCase):
    def test_groups_and_rigid_bonds(self):
        cases = [
            ("CCCCC", 2),
            ("CC(=O)NCC", 1),
            ("CCS(=O)(=O)NCC", 2),
            ("C1CCCCC1", 0),
            ("Cc1ccccc1", 0),
            ("c1ccccc1-c1ccccc1", 1),
        ]
        for smiles, count in cases:
            with self.subTest(smiles=smiles):
                mol = Chem.MolFromSmiles(smiles)
                torsions = Torsions(mol, device="cpu")
                self.assertEqual(torsions.count, count)
                group = {
                    atom: i
                    for i, atoms in enumerate(torsions.groups)
                    for atom in atoms
                }
                self.assertEqual(set(group), set(range(mol.GetNumAtoms())))
                rotors = {frozenset(bond) for bond in torsions.bonds}
                for bond in mol.GetBonds():
                    a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                    self.assertEqual(group[a] != group[b], frozenset((a, b)) in rotors)

    def test_rotation(self):
        mol = Chem.MolFromSmiles("CCCC")
        t = Torsions(mol, device="cpu")
        self.assertEqual(t.bonds, ((1, 2),))
        x = torch.tensor([[[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., 1., 0.]]])
        angles = torch.tensor([[torch.pi / 2]])
        new = t.apply(x, angles)
        torch.testing.assert_close(new[0, :3], x[0, :3])
        torch.testing.assert_close(new[0, 3], torch.tensor([1., 0., 1.]))

    def test_batched_geometry(self):
        mol, one = _ligand("CCCOc1ccc(CCCNCC)cc1")
        t = Torsions(mol, device="cpu")
        x = one.expand(3, -1, -1)
        angles = torch.linspace(-1.2, 1.7, 3 * t.count, dtype=x.dtype).reshape(3, -1)
        y = t.apply(x, angles)
        for i, angle in enumerate(angles):
            torch.testing.assert_close(y[i:i + 1], t.apply(x[i:i + 1], angle[None]))
        torch.testing.assert_close(t.apply(x, torch.zeros_like(angles)), x)
        # Bond lengths and each local bond angle are preserved.
        for atom in mol.GetAtoms():
            indices = [atom.GetIdx(), *(n.GetIdx() for n in atom.GetNeighbors())]
            torch.testing.assert_close(
                torch.cdist(x[:, indices], x[:, indices]),
                torch.cdist(y[:, indices], y[:, indices]),
            )
        for indices in t.groups:
            torch.testing.assert_close(
                torch.cdist(x[:, indices], x[:, indices]),
                torch.cdist(y[:, indices], y[:, indices]),
            )
        self.assertGreater((y - x).abs().max(), 0.1)
        rotation = x.new_tensor([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        translation = x.new_tensor([7, -2, 9])
        torch.testing.assert_close(
            t.apply(x @ rotation + translation, angles), y @ rotation + translation
        )

    def test_gradients(self):
        mol, x = _ligand("CCCCCC")
        t = Torsions(mol, device="cpu")
        x.requires_grad_()
        angles = torch.linspace(-0.3, 0.7, t.count, dtype=x.dtype)[None]
        angles.requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(t.apply, (x, angles)))
        weights = torch.arange(x.numel(), dtype=x.dtype).reshape_as(x)
        grad, = torch.autograd.grad((t.apply(x, angles) * weights).sum(), angles)
        self.assertTrue(torch.all(grad.abs() > 1e-6))

    def test_devices(self):
        mol, x = _ligand("CCCCCC")
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if torch.backends.mps.is_available():
            devices.append("mps")
        x = x.float()
        expected = Torsions(mol, device="cpu").apply(x, torch.ones(1, 3))
        for device in devices:
            with self.subTest(device=device):
                t = Torsions(mol, device=device)
                angle = torch.ones(1, t.count, device=device, requires_grad=True)
                y = t.apply(x.to(device), angle)
                torch.testing.assert_close(y.detach().cpu(), expected)
                y.sum().backward()
                self.assertTrue(torch.isfinite(angle.grad).all().item())


if __name__ == "__main__":
    unittest.main()
