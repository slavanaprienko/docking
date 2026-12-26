"""Capacity, rotation and candidate order invariants for polar contacts."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation

from . import clasp


def polar(point, axis, donor):
    return [*point, *axis, 1.5, 0, int(donor), int(not donor), 0]


class ClaspTests(TestCase):
    def test_per_atom_capacity(self):
        i = np.array([0, 0, 1, 1, 1, 2])
        j = np.array([1, 2, 0, 2, 1, 1])
        raw = np.array([1, 1, 1, 1, 1, 0.1])
        mass = clasp.share(i, j, raw)
        self.assertTrue((mass <= raw).all())
        for index in (i, j):
            self.assertLessEqual(np.bincount(index, weights=mass).max(), 1 + 1e-12)
        np.testing.assert_allclose(clasp.share(j, i, raw), mass)

    def setUp(self):
        self.g = Chem.MolFromSmiles("N")
        self.x = np.array(
            [
                [polar([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], True)],
                [polar([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], True)],
                [polar([10.0, 3.0, 6.0], [1.0, 0.0, 0.0], True)],
            ]
        )
        self.r = np.array([polar([2.9, 0.0, 0.0], [-1.0, 0.0, 0.0], False)])

    def measure(self, ligand, protein):
        encoded = SimpleNamespace(
            ligand=ligand,
            protein=protein,
            atom_info=[{"name": "O"}] * len(protein),
            residues=np.arange(len(protein)),
        )
        return clasp.contacts(encoded, self.g)

    def test_orientation_and_repeated_partners(self):
        expected = self.measure(self.x, self.r)
        np.testing.assert_allclose(expected[0, :6], [1, 1, 0, 1, 0, 0], atol=1e-7)
        self.assertEqual(expected[1, 0], 0)
        self.assertFalse(expected[2].any())
        many = self.measure(self.x, np.repeat(self.r, 2, axis=0))
        np.testing.assert_allclose(many[0, :6], [2, 1, 0, 0.5, 0, 0], atol=1e-7)
        # A pre-existing hydrogen bond competes for the same acceptor.
        partner = np.array([polar([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], True)])
        rivals = self.measure(self.x, np.concatenate([self.r, partner]))
        self.assertAlmostEqual(rivals[0, 2], 1.0)

    def test_query_batches_and_rigid_motion(self):
        order = [2, 0, 0, 1, 0]
        batch = self.measure(self.x[order], self.r)
        single = np.concatenate([self.measure(self.x[[i]], self.r) for i in order])
        np.testing.assert_array_equal(single, batch)
        r = Rotation.from_rotvec([0.2, 0.1, -0.8]).as_matrix()

        def motion(data):
            x = data.copy()
            x[..., :3] = data[..., :3] @ r + np.array([40.0, 32.0, -19.0])
            x[..., 3:6] = data[..., 3:6] @ r
            return x

        np.testing.assert_allclose(
            self.measure(motion(self.x[order]), motion(self.r)), batch, atol=1e-6
        )
