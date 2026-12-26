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

    def measure(self, ligand, protein, *, latch=False):
        encoded = SimpleNamespace(
            ligand=ligand,
            protein=protein,
            atom_info=[{"name": "O"}] * len(protein),
            residues=np.arange(len(protein)),
        )
        return clasp.contacts(encoded, self.g, latch=latch)

    def test_cinch_preserves_total_capacity_without_counting_both_ends_twice(self):
        raw = self.measure(self.x, self.r)
        compact = clasp.contract(raw)
        self.assertEqual(compact.shape, (3, 12))
        self.assertAlmostEqual(compact[0, 1], 1.0)
        self.assertFalse(compact[:, 6:].any())
        values = np.zeros_like(raw)
        values[:, clasp.NAMES.index("clasp.ligand_ion.shared")] = 1
        values[:, clasp.NAMES.index("clasp.backbone_acceptor.shared")] = 1
        mixed = clasp.contract(values)
        np.testing.assert_array_equal(mixed[:, [1, 7]], np.full((3, 2), 0.5))
        with self.assertRaises(ValueError):
            clasp.contract(raw[:, :-1])

    def test_equal_size_control_shares_only_at_one_end(self):
        # Both receptors compete for the same donor. Each acceptor has
        # only that partner and would assign it full occupancy in Latch.
        both = np.repeat(self.r, 2, axis=0)
        together = self.measure(self.x, both)
        separate = self.measure(self.x, both, latch=True)
        self.assertEqual(len(clasp.LATCH), len(clasp.NAMES))
        self.assertTrue(set(clasp.LATCH).isdisjoint(clasp.NAMES))
        np.testing.assert_allclose(together[:, :6], separate[:, :6])
        idx = clasp.NAMES.index("clasp.backbone_acceptor.shared")
        self.assertAlmostEqual(together[0, idx], 1)
        self.assertAlmostEqual(separate[0, idx], 2)
        np.testing.assert_array_equal(
            self.measure(self.x, self.r), self.measure(self.x, self.r, latch=True)
        )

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
