"""Coverage, symmetry and vote invariants for Compass Rose and Weir."""

import unittest

import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation

from .basins import Basins, Rule
from .engine import diverse
from .weir import Ballot, cover, protocol, rose, thin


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

    def test_coverage_across_rounds_preserves_prefixes(self):
        poses = self.pose + np.arange(6)[:, None, None] * [2, 0, 0]
        xyz = np.tile(poses, (3, 1, 1))
        d2 = np.mean(np.square(xyz[:, None] - xyz).sum(axis=-1), axis=-1)
        kernel = np.exp(-0.5 * d2)
        mass = np.tile([1, 2, 4, 3, 7, 2], 3).astype(float)
        chosen = cover(d2, kernel, mass, 13, 9)
        self.assertEqual(chosen[0], 13)
        self.assertEqual(len(chosen), 6)
        self.assertEqual(set(np.asarray(chosen) % 6), set(range(6)))
        for n in range(1, 10):
            self.assertEqual(cover(d2, kernel, mass, 13, n), chosen[:n])
        with self.assertRaises(ValueError):
            cover(d2, kernel, -mass, 13, 9)

    def test_settings_count_includes_rotations_and_independent_search(self):
        from types import SimpleNamespace
        from .rank import parameter_count

        arguments = dict(
            current="unbiased",
            basin="mode",
            drift=True,
            force=SimpleNamespace(weights=dict.fromkeys(range(68))),
            cofactors=True,
            strain_guard=True,
        )
        weights = {f"cove.{i}": 0 for i in range(881)}
        model = SimpleNamespace(weights=weights)
        base = parameter_count(model, **arguments)
        for name, delta in (("rose", 2), ("weir", 17)):
            self.assertEqual(len(protocol(name)), delta)
            for repeat, extra in ((None, 0), ("three", 4)):
                self.assertEqual(
                    parameter_count(model, **arguments, repeats=repeat, coverage=name),
                    base + delta + extra,
                )
            with self.assertRaises(ValueError):
                parameter_count(model, **arguments, coverage=name, shortlist=128)
        weights.update({f"cove.more{i}": 0 for i in range(20)})
        with self.assertRaises(ValueError):
            parameter_count(model, **arguments, coverage="weir")
        with self.assertRaises(ValueError):
            protocol("unknown")
