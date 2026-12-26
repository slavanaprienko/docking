"""Unrestrained torsion proposal geometry and input isolation."""

import unittest

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

from .marlinspike import graft, propose


class Proposals(unittest.TestCase):
    def setUp(self):
        g = Chem.AddHs(Chem.MolFromSmiles("CCOC(C)CCC(=O)NC"))
        AllChem.EmbedMultipleConfs(g, numConfs=12, randomSeed=37)
        self.graph = Chem.RemoveHs(g)
        self.xyz = np.stack([c.GetPositions() for c in self.graph.GetConformers()])
        self.scores = -np.arange(len(self.xyz))

    def test_invariance_under_joint_rigid_motion(self):
        rotation = Rotation.from_rotvec([0.9, -0.3, 0.1]).as_matrix()
        shift = np.array([12.0, -0.3, 6.0])
        for name in ("marlinspike", "gimbal"):
            x = propose(self.graph, self.xyz, self.scores, name, limit=37)
            y = propose(
                self.graph, self.xyz @ rotation + shift, self.scores, name, limit=37
            )
            self.assertEqual(x.shape, (37, len(self.xyz[0]), 3))
            np.testing.assert_allclose(x @ rotation + shift, y, atol=1e-9)

    def test_scan_preserves_distances_over_one_and_two_bonds(self):
        x = propose(self.graph, self.xyz[:1], self.scores[:1], "gimbal")
        self.assertGreater(len(x), 0)
        a, b = np.where(Chem.GetDistanceMatrix(self.graph) <= 2)
        dist = np.linalg.norm(x[:, a] - x[:, b], axis=-1)
        initial = np.linalg.norm(self.xyz[0, a] - self.xyz[0, b], axis=-1)
        np.testing.assert_allclose(dist - initial, 0.0, atol=1e-10)

    def test_transport_preserves_branch_and_skips_antiparallel(self):
        parent = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
        donors = np.array(
            [[[1.0, 1.0, 1.0], [1.0, 2.0, 1.0], [2.0, 3.0, 1.0]], -parent]
        )
        x = graft(parent, donors, 0, 1, [1, 2])
        np.testing.assert_allclose(x, [[[1.0, 0.0, 0.0], [2.0, -1.0, 0.0]]], atol=1e-12)

    def test_empty_and_invalid_requests(self):
        ring = Chem.MolFromSmiles("c1ccccc1")
        x = propose(ring, self.xyz[:, :6], self.scores, "gimbal")
        self.assertEqual(x.shape, (0, 6, 3))
        x = propose(self.graph, self.xyz[:1], self.scores[:1], "marlinspike")
        self.assertEqual(len(x), 0)
        for name, size in (("other", 1), ("gimbal", 0), ("gimbal", 1153)):
            with self.assertRaises(ValueError):
                propose(self.graph, self.xyz, self.scores, name, limit=size)
