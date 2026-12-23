import itertools
import tempfile
import unittest
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem

from ._anchors import setup, _FLOOR, _assign


def make_ccd(path, smiles):
    mol = Chem.MolFromSmiles(smiles)
    document = gemmi.cif.Document()
    block = document.add_new_block("synthetic")
    atoms = block.init_loop("_chem_comp_atom.", ("atom_id", "type_symbol", "charge"))
    names = tuple(f"A{i:02d}" for i in range(mol.GetNumAtoms()))
    for atom, name in zip(mol.GetAtoms(), names, strict=True):
        atoms.add_row((name, atom.GetSymbol(), str(atom.GetFormalCharge())))
    kind = {Chem.BondType.SINGLE: "SING", Chem.BondType.DOUBLE: "DOUB",
            Chem.BondType.TRIPLE: "TRIP", Chem.BondType.AROMATIC: "AROM"}
    rows = block.init_loop("_chem_comp_bond.", ("atom_id_1", "atom_id_2", "value_order"))
    for bond in mol.GetBonds():
        rows.add_row((names[bond.GetBeginAtomIdx()], names[bond.GetEndAtomIdx()], kind[bond.GetBondType()]))
    document.write_file(str(path))
    return names


def anchor(ccd, names, xyz, weight=1.):
    return dict(ccd=ccd, names=names, xyz=np.asarray(xyz, dtype=np.float64), weight=weight)


class PatchPriorTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="test-", dir=Path(__file__).resolve().parent)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_partial_assignment_matches_brute_force(self):
        rng = np.random.default_rng(522)
        utility = rng.uniform(0, 1, (9, 4, 3))
        utility[0] = [[.9, .23, .01], [.8, 0, .03], [.02, .05, .07], [.04, .02, .9]]
        matching = _assign(utility)

        def value(table, assignment):
            return sum(table[i, j] - _FLOOR for i, j in enumerate(assignment) if j >= 0)

        for table, assigned in zip(utility, matching):
            valid = assigned[assigned >= 0]
            self.assertEqual(len(valid), len(set(valid)))
            self.assertTrue(all(table[i, j] > _FLOOR for i, j in enumerate(assigned) if j >= 0))
            best = max(value(table, proposal) for proposal in itertools.product(range(-1, 3), repeat=4)
                       if len([j for j in proposal if j >= 0]) == len(set(j for j in proposal if j >= 0)))
            self.assertAlmostEqual(value(table, assigned), best)

    def test_score_displacement_and_distance_compatibility(self):
        path = self.root / "ethanol.cif"
        names = make_ccd(path, "CCO")
        xyz = np.array([[0, 0, 0], [1.5, 0, 0], [1.9, 1.3, 0.]], dtype=float)
        model = setup(path, names, [anchor(path, names, xyz)])
        shift = np.array([.4, -.2, .3])
        stretched = xyz.copy()
        stretched[-1, 1] += .85
        poses = np.stack((xyz, xyz + shift, stretched, xyz + 10))
        values = model.score(poses)
        np.testing.assert_allclose(values["score"][0], 1.)
        self.assertTrue(0 < values["score"][1] < values["score"][0])
        self.assertTrue(0 < values["coherence"][2] < values["coherence"][1])
        self.assertEqual(values["score"][3], 0.)
        self.assertEqual(values["coverage"][3], 0.)
        delta, weight = model.displacement(poses)
        np.testing.assert_allclose(delta[1], np.tile(-shift, (len(names), 1)), atol=1e-12)
        self.assertTrue(np.all(weight[1] > 0.))
        self.assertFalse(weight[-1].any())
        self.assertFalse(delta[-1].any())
        self.assertTrue(all(value.shape == (4,) and np.isfinite(value).all() for value in values.values()))

    def test_equivariant_scores_and_displacements_under_atom_permutations(self):
        path = self.root / "aromatic.cif"
        names = make_ccd(path, "CC(=O)Nc1ccc(F)cc1")
        rng = np.random.default_rng(1567)
        source_xyz = rng.normal(0, 2., size=(len(names), 3))
        source2 = source_xyz + rng.normal(0, .25, size=source_xyz.shape)
        poses = source_xyz + rng.normal(0, .45, size=(5, *source_xyz.shape))
        model = setup(path, names, [anchor(path, names, source_xyz, 1.), anchor(path, names, source2, .50)])
        score = model.score(poses)
        delta, weight = model.displacement(poses)

        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotation[:, 0] *= np.linalg.det(rotation)
        translation = [7.2, -9.1, 10.4]
        q_order = rng.permutation(len(names))
        a_order = rng.permutation(len(names))

        def reordered_name(order):
            return tuple(names[i] for i in order)

        changed = setup(path, reordered_name(q_order), [
            anchor(path, reordered_name(a_order), (source2 @ rotation.T + translation)[a_order], .50),
            anchor(path, names, source_xyz @ rotation.T + translation, 1.),
        ])
        transformed = (poses @ rotation.T + translation)[:, q_order]
        for name, value in changed.score(transformed).items():
            np.testing.assert_allclose(value, score[name], rtol=1e-12, atol=1e-12)
        moved, confidence = changed.displacement(transformed)
        np.testing.assert_allclose(moved, (delta @ rotation.T)[:, q_order], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(confidence, weight[:, q_order], rtol=1e-12, atol=1e-12)

    def test_symmetry_and_competing_template_directions(self):
        ethane = self.root / "ethane.cif"
        methane = self.root / "methane.cif"
        q_names = make_ccd(ethane, "CC")
        a_names = make_ccd(methane, "C")
        model = setup(ethane, q_names, [anchor(methane, a_names, [[0, 0, 0]])])
        symmetric = np.array([[[-.7, 0, 0], [.7, 0, 0]]])
        score = model.score(symmetric)
        delta, confidence = model.displacement(symmetric)
        self.assertEqual(score["coverage"][0], .5)
        self.assertEqual(score["certainty"][0], 0.)
        np.testing.assert_array_equal(confidence, 0.)
        np.testing.assert_array_equal(delta, 0.)

        right = anchor(methane, a_names, [[.8, 0, 0]])
        left = anchor(methane, a_names, [[-.8, 0, 0]])
        p = np.zeros((1, 1, 3))
        only = setup(methane, a_names, [right])
        both = setup(methane, a_names, [right, left])
        _, single_weight = only.displacement(p)
        delta, combined_weight = both.displacement(p)
        np.testing.assert_allclose(delta, 0., atol=1e-14)
        self.assertGreater(single_weight[0, 0], combined_weight[0, 0])
        self.assertGreater(combined_weight[0, 0], 0.)

    def test_empty_and_incompatible_templates_and_shape_errors(self):
        path = self.root / "unused.cif"
        empty = setup(path, ["A"], [])
        xyz = np.zeros((2, 1, 3))
        for value in empty.score(xyz).values():
            np.testing.assert_array_equal(value, np.zeros(2))
        delta, weight = empty.displacement(xyz)
        np.testing.assert_array_equal(delta, 0.)
        np.testing.assert_array_equal(weight, 0.)
        self.assertEqual(empty.displacement(xyz[:0])[0].shape, (0, 1, 3))
        with self.assertRaises(ValueError):
            empty.score(np.zeros((2, 2, 3)))
        with self.assertRaises(ValueError):
            empty.score(np.full((2, 1, 3), np.nan))

        cation, anion = self.root / "positive.cif", self.root / "negative.cif"
        names = make_ccd(cation, "[NH4+]")
        other = make_ccd(anion, "[NH2-]")
        incompatible = setup(cation, names, [anchor(anion, other, [[0., 0., 0.]])])
        np.testing.assert_array_equal(incompatible.score(xyz)["score"], 0.)
        np.testing.assert_array_equal(incompatible.displacement(xyz)[1], 0.)
        with self.assertRaises(ValueError):
            setup(cation, names, [anchor(anion, other, [[0., 0., 0.]], weight=0.)])
        with self.assertRaises(ValueError):
            setup(cation, ["wrong"], [anchor(anion, other, [[0., 0., 0.]])])


if __name__ == "__main__":
    unittest.main()
