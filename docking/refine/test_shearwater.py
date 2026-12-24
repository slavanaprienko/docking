"""Check finite kinematics independently of the learned correction."""

import unittest

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

from . import shearwater as S
from . import helm


class Kinematics(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(71)
        graph = Chem.AddHs(Chem.MolFromSmiles("CCOC[C@H](C)CC(=O)NC1CCCCC1"))
        self.assertEqual(AllChem.EmbedMolecule(graph, randomSeed=2), 0)
        self.graph = Chem.RemoveHs(graph)
        self.joints = S.joints(self.graph)
        self.x = self.graph.GetConformer().GetPositions()[None]
        self.matrix = S.frame(self.x, self.joints)

    def test_finite_angles_follow_the_differential(self):
        dx = self.rng.normal(size=(1, self.matrix.shape[-1]))
        actual = (S.apply(self.x, self.joints, dx * 1.0e-7) - self.x) / 1.0e-7
        expected = self.matrix @ dx[..., None]
        np.testing.assert_allclose(actual.reshape(-1), expected.reshape(-1), atol=5.0e-6)

    def test_proper_rotations_preserve_bonds_angles_rings_and_stereo(self):
        graph = self.graph
        j = self.joints
        self.assertGreater(len(j.a), 2)
        amide = graph.GetSubstructMatch(Chem.MolFromSmarts("C(=O)N"))
        self.assertFalse(any({a, b} == {amide[0], amide[2]} for a, b in zip(j.a, j.b)))
        for a, b in zip(j.a, j.b):
            self.assertFalse(graph.GetBondBetweenAtoms(int(a), int(b)).IsInRing())
        x = np.repeat(self.x, 10, axis=0)
        y = S.apply(x, j, self.rng.uniform(-0.3, 0.3, size=(len(x), len(j.a) + 6)))
        local = Chem.GetDistanceMatrix(graph) <= 2
        for ring in graph.GetRingInfo().AtomRings():
            local[np.ix_(ring, ring)] = True
        a, b = np.where(local)
        np.testing.assert_allclose(
            np.linalg.norm(y[:, a] - y[:, b], axis=-1),
            np.linalg.norm(x[:, a] - x[:, b], axis=-1),
            atol=1.0e-10,
        )
        center, _ = Chem.FindMolChiralCenters(graph)[0]
        arms = [atom.GetIdx() for atom in graph.GetAtomWithIdx(center).GetNeighbors()]
        actual = np.linalg.det(y[:, arms] - y[:, center, None])
        expected = np.linalg.det(x[:, arms] - x[:, center, None])
        np.testing.assert_allclose(actual, expected, atol=1.0e-10)

    def test_covariant_motion_is_independent_of_lab_coordinates(self):
        rotation = Rotation.random(random_state=self.rng).as_matrix()
        shift = [7.0, -9.0, 1.0]
        x = self.x @ rotation + shift
        forces = self.rng.normal(size=self.x.shape)
        step = S.solve(self.matrix, forces)
        other = S.solve(S.frame(x, self.joints), forces @ rotation)
        np.testing.assert_allclose(
            S.apply(x, self.joints, other), S.apply(self.x, self.joints, step) @ rotation + shift, atol=1.0e-9
        )

    def test_rigid_shapes_and_zero_displacements(self):
        graph = Chem.MolFromSmiles("c1ccccc1")
        j = S.joints(graph)
        self.assertEqual(len(j.a), 0)
        x = self.x[:, :6]
        beta = S.solve(S.frame(x, j), np.zeros_like(x))
        np.testing.assert_allclose(S.apply(x, j, beta), x, atol=1.0e-12)
        self.assertEqual(S.contact_floor(x, j).shape, (1, 0))

    def test_displacement_does_not_cross_basins_or_depend_on_pose_order(self):
        x = np.concatenate([self.x, self.x + 0.7, self.x - 18.0])
        votes = np.array([0.3, 0.8, 0.4])
        delta = S.drift(x, votes)
        self.assertGreater(delta[0].min(), 0.12)
        self.assertLess(delta[1].max(), 0.0)
        np.testing.assert_allclose(delta[2], 0.0, atol=1.0e-8)
        np.testing.assert_allclose(S.drift(x[::-1] + 5.0, votes[::-1]), delta[::-1], atol=1.0e-10)
        np.testing.assert_array_equal(S.drift(self.x, votes[:1]), 0.0)
        with self.assertRaises(ValueError):
            S.drift(x, votes[:2])

    def test_spatial_features_only_use_relative_positions(self):
        count, atoms = 6, self.x.shape[1]
        x = self.x + self.rng.normal(size=(count, atoms, 3))
        f = self.rng.normal(size=x.shape).astype(np.float32)
        local = self.rng.normal(size=(count, atoms, 144)).astype(np.float32)
        vectors = self.rng.normal(size=(count, atoms, 35, 3)).astype(np.float32)
        a = self.rng.normal(size=(count, atoms, 160)).astype(np.float32)
        center = np.array([2.0, 7.0, -3.0])
        scalar, v = helm.features(x, f, local, vectors, a, center)
        other, w = helm.features(x + 5.0, f, local, vectors, a, center + 5.0)
        np.testing.assert_allclose(scalar, other, atol=1.0e-3)
        np.testing.assert_allclose(v, w, atol=1.0e-3)
