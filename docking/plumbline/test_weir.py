"""Coverage, symmetry and vote invariants for the experimental shortlist."""

import unittest

import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation

from .basins import Basins, Rule
from .engine import diverse
from .weir import Ballot, rose, thin


class Weir(unittest.TestCase):
    def setUp(self):
        self.graph = Chem.MolFromSmiles("CNC")
        self.pose = np.array([[-1.3, 0, 0], [0, 0.8, 0], [1.3, 0, 0]])

    def test_equivalent_atoms_cannot_occupy_extra_slots(self):
        x = self.pose
        xyz = np.stack([x, x[::-1], x + 0.1, x + 2.0, x - 5.0])
        values = -np.arange(5)
        # Fill the last slot with the highest score when only three groups exist.
        for n, expected in [(1, [0]), (3, [0, 3, 4]), (4, [0, 1, 3, 4]), (5, range(5))]:
            np.testing.assert_array_equal(
                thin(self.graph, xyz, values, Rule(limit=n)), expected
            )
        with self.assertRaises(ValueError):
            thin(self.graph, xyz, values[:-1], Rule())

    def test_coverage_prefers_an_unrepresented_peak(self):
        xyz = self.pose + np.array([0, 1.1, 8, 8.2])[:, None, None] * [1, 0, 0]
        values = np.array([1.1, 1.0, 0.8, 0.7])
        policy = Rule()
        bank = Basins(xyz, values, graph=self.graph, limit=4)
        self.assertEqual(rose(bank, policy, 0, count=2), [0, 2])
        self.assertEqual(rose(bank, policy, 1, count=1), [1])
        with self.assertRaises(ValueError):
            rose(bank, policy, 4)

    def test_standard_vote_matches_the_existing_ranker(self):
        rng = np.random.default_rng(715)
        policy = Rule(limit=32, fraction=0.85)
        xyz = self.pose + rng.normal(0, 2, (200, 1, 3))
        values = rng.normal(size=len(xyz))
        bank = Basins(xyz, values, graph=self.graph, limit=policy.limit)
        expected = diverse(xyz, bank.free_energy(policy), 9)
        x = Ballot.choose(self.graph, xyz, values, policy, spread=False)
        self.assertEqual(x.ordinary, expected)
        self.assertEqual(x.compass[0], expected[0])
        for mode in [False, True]:
            a = Ballot.choose(self.graph, xyz, values, policy, spread=mode)
            b = Ballot.choose(
                self.graph,
                xyz @ Rotation.random(random_state=3).as_matrix() + 4,
                values + 9.0,
                policy,
                spread=mode,
            )
            np.testing.assert_array_equal(a.ids, b.ids)
            self.assertEqual(a.compass, b.compass)
            self.assertEqual(len(a.compass), 9)
            normal, varied = a.output(self.graph, xyz, values)
            np.testing.assert_array_equal(normal[0], varied[0])

    def test_fallback_does_not_reintroduce_symmetric_duplicates(self):
        x = self.pose
        xyz = np.stack([x, x[::-1], x + 2.0, x[::-1] + 2.0])
        ballot = Ballot.choose(
            self.graph, xyz, -np.arange(len(xyz)), Rule(limit=1), spread=True
        )
        self.assertEqual(ballot.compass, [0, 2])
        self.assertEqual(ballot.ordinary, [0, 1, 2, 3])
