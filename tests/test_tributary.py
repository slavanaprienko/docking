"""Local, synthetic tests only. No Headwaters archive or old docking fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import io
import json
import unittest

import numpy as np
from rdkit import Chem

from docking.tributary import chemistry, eddy
from docking.tributary.output import as_sdf

try:
    from docking.tributary import _rill, observables
except ImportError:
    _rill = None


def sample(shift=(0.0, 0.0, 0.0)):
    # Synthetic disconnected pocket wall with one acceptor and one donor.
    rows = []
    for j, (atom, res, x, y, z) in enumerate(
        [
            ("OG", "SER", 3.27, 2.45, 0.51),
            ("CB", "SER", 3.49, 3.65, 0.66),
            ("C", "ALA", -2.67, 3.28, 1.4),
            ("O", "ALA", -2.35, 2.50, 2.31),
            ("N", "GLY", -1.85, -3.35, -2.0),
            ("CA", "GLY", -0.55, -3.78, -2.23),
            ("CA", "ALA", -0.3, 2.6, -3.41),
            ("CA", "ALA", -0.3, -2.65, 3.7),
            ("CA", "ALA", -4.62, -1.22, 0.3),
            ("CA", "ALA", 4.95, -0.16, -1.7),
        ]
    ):
        rows.append(
            f"ATOM  {j + 1:5d} {atom:^4} {res} A{j // 2 + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
            f"  1.00 20.00          {atom[0]:>2}  "
        )
    mol = Chem.MolFromSmiles("COCCC")
    points = np.array(
        [
            [-2.39, 0.13, 0.53],
            [-1.17, -0.34, -0.02],
            [0.04, 0.35, 0.12],
            [1.25, -0.49, 0.34],
            [1.43, -0.86, 1.81],
        ]
    ) + np.asarray(shift)
    mol.AddConformer(Chem.Conformer(len(points)))
    return (
        ("\n".join(rows) + "\nEND\n").encode(),
        as_sdf(mol, points).encode(),
        b"[[0,0,0],[12,12,12]]",
    )


class ChemistryTests(unittest.TestCase):
    def test_unknown_box_and_multiple_queries_rejected(self):
        pdb, query, box = sample()
        for wrong in (b"[0,0,0]", b"[[0,0,NaN],[8,8,8]]", b"[[0,0,0],[8,8,0]]"):
            with self.assertRaises(ValueError):
                chemistry.prepare(pdb, query, wrong)
        with self.assertRaises(ValueError):
            chemistry.prepare(pdb, query + query, box)
        with self.assertRaises(ValueError):
            chemistry.prepare(b"", query, box)

    def test_atom_chemistry(self):
        self.assertEqual(chemistry.protein_kind("O", "ASP", "OD1"), "O-")
        self.assertEqual(chemistry.protein_kind("O", "GLY", "O"), "O")
        self.assertEqual(chemistry.protein_kind("ZN", "ZN", "ZN"), "M")
        m = Chem.MolFromSmiles("CC(=O)NCC")
        self.assertEqual(chemistry.ligand_kind(m.GetAtomWithIdx(3)), "NH")
        self.assertTrue(chemistry.amide(m.GetBondBetweenAtoms(1, 3)))
        self.assertEqual(len(chemistry.identities(Chem.MolFromSmiles("c1ccccc1"))), 12)

    def test_query_origin_is_irrelevant(self):
        a, b = (
            chemistry.prepare(*sample()),
            chemistry.prepare(*sample([5.0, -3.0, 1.0])),
        )
        np.testing.assert_allclose(a.ligand, b.ligand, atol=1.0e-12)
        self.assertEqual(len(a.hinges), 2)

    def test_field_jacobian_and_equivariance(self):
        a = chemistry.prepare(*sample())
        field = eddy.Field(a)
        x = a.ligand[:, :3]
        j, q = field.design(x)
        delta = np.random.default_rng(17).normal(size=len(j.T)) * 1.0e-6
        diff = eddy.move(x, a.hinges, delta) - x
        np.testing.assert_allclose(diff.ravel(), j @ delta, atol=1.0e-10)
        rot = eddy.rotation(np.array([0.2, 0.4, -0.8]))
        offset = np.array([3.5, -0.7, 2.2])
        w = np.random.default_rng(12).normal(size=eddy.WIDTH)
        self.assertEqual(len(eddy.names()), len(w))
        y = field.step(x, w, 0.5)
        a.protein[:, :3] = a.protein[:, :3] @ rot + offset
        a.box[0] = a.box[0] @ rot + offset
        mapped = eddy.Field(a).step(x @ rot + offset, w, 0.5)
        np.testing.assert_allclose(mapped, y @ rot + offset, atol=1.0e-9)


@unittest.skipIf(_rill is None, "Build the Rill kernel for native tests")
class KernelTests(unittest.TestCase):
    def setUp(self):
        self.a = chemistry.prepare(*sample())
        self.pocket = self.a.native()

    def test_force_derivatives(self):
        for grid in (True, False):
            analytic, fd = self.pocket.gradients(grid)
            np.testing.assert_allclose(analytic, fd, atol=1.0e-4, rtol=1.0e-5)

    def test_repeatability_and_bond_geometry(self):
        a = self.pocket.search(seed=17, breadth=16, rounds=2)
        b = self.pocket.search(seed=17, breadth=16, rounds=2)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertEqual(a["attempts"], 64)
        self.assertGreater(len(a["energy"]), 1)
        self.assertTrue(np.all(np.diff(a["energy"][:, 0]) >= 0))
        d = Chem.GetDistanceMatrix(self.a.mol)
        x = self.a.ligand[:, :3]

        def norms(y):
            return np.linalg.norm(y[:, None] - y[None, :], axis=-1)

        for pose in a["xyz"]:
            np.testing.assert_allclose(
                norms(pose)[d <= 2], norms(x)[d <= 2], atol=1.0e-8
            )
        m = next(
            Chem.ForwardSDMolSupplier(
                io.BytesIO(as_sdf(self.a.mol, a["xyz"][0]).encode())
            )
        )
        self.assertEqual(Chem.MolToSmiles(m), Chem.MolToSmiles(self.a.mol))

    def test_measurements(self):
        a = self.pocket.search(breadth=12, rounds=1)
        x, d = observables.measure(self.pocket, a)
        self.assertEqual(len(set(observables.names())), x.shape[1])
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x[:, 0], a["energy"][:, 0], rtol=1.0e-6)
        np.testing.assert_array_equal(d, d.T)
        self.assertTrue(np.all(np.diag(d) == 0))
        with self.assertRaises(ValueError):
            self.pocket.measurements(a["xyz"][:, :1], a["energy"], a["angles"])

    def test_bad_native_indices_fail_safely(self):
        arguments = [
            self.a.box,
            self.a.protein,
            self.a.ligand,
            self.a.edges,
            self.a.hinges,
            self.a.symmetry,
        ]
        for idx, bad in [
            (3, [[]]),
            (4, [[0, 1, 3, 65, 2, 3, 2]]),
            (5, [[0, 0, 2, 3, 4]]),
        ]:
            copy = arguments.copy()
            copy[idx] = bad
            with self.assertRaises(ValueError):
                _rill.Pocket(*copy)
        for key, invalid in (
            ("breadth", -2),
            ("limit", 0),
            ("spacing", 0.1),
            ("rounds", -1),
        ):
            with self.assertRaises(ValueError):
                self.pocket.search(**{key: invalid})


class ControlTests(unittest.TestCase):
    def test_training_authentication(self):
        from research.tributary.kit import Training

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "allowlist.json").write_text(json.dumps({"suite": "invalid"}))
            (root / "reader.py").write_text(
                "raise AssertionError('untrusted reader ran')"
            )
            with self.assertRaisesRegex(ValueError, "pinned"):
                Training(root)

    def test_inference_tree(self):
        from docking.tributary.forest import Forest

        small = dict(
            roots=[0],
            feature=[0, -1, -1],
            value=[0.0, 7.0, -4.0],
            left=[1, 1, 2],
            right=[2, 1, 2],
        )
        tree = Forest(small, 1)
        np.testing.assert_array_equal(
            tree.predict([[-3.0], [0.0], [1.0]]), [7.0, 7.0, -4.0]
        )
        with self.assertRaises(ValueError):
            Forest(dict(small, roots=[3]), 1)
        with self.assertRaises(ValueError):
            tree.predict([[np.inf]])

    @unittest.skipIf(_rill is None, "Build Rill for the training pipeline")
    def test_training_target_no_rigid_alignment(self):
        from research.tributary.labels import distances

        mol = Chem.MolFromSmiles("CCC")
        mol.AddConformer(Chem.Conformer(3))
        target = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.1]])
        scores = distances(
            mol, np.stack([target[::-1], target + [0.0, 0.0, 3.0]]), target
        )
        np.testing.assert_allclose(scores, [0.0, 3.0], atol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
