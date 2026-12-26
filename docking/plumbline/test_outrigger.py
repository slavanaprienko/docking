"""Tests of atomwise overlap and voting diagnostics on fixed coordinates."""

import unittest

import numpy as np
from rdkit import Chem
from scipy.spatial.transform import Rotation

from .basins import Basins, Rule
from .outrigger import consensus, overlap, sphere


class Outrigger(unittest.TestCase):
    def test_permutation_must_be_a_single_graph_match(self):
        g = Chem.MolFromSmiles("CCC")
        x = np.array([[0, 0, 0], [2, 0, 0], [4, 0, 0]], float)
        y = np.stack([x, x[::-1], x[[0, 1, 0]]])
        k = overlap(g, y, 1.4)
        self.assertAlmostEqual(k[0, 1], 1.0)
        self.assertLess(k[0, 2], 1.0)
        rotation = Rotation.from_rotvec([0.7, 0.8, -1.3]).as_matrix()
        np.testing.assert_allclose(k, overlap(g, y @ rotation + [6, 7, 8], 1.4))
        np.testing.assert_allclose(k, k.T)

    def test_partial_agreement_does_not_reward_a_rigid_translation(self):
        g = Chem.MolFromSmiles("CON")
        x = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float)
        y = x.copy()
        y[2, 1] += np.sqrt(12)
        k = overlap(g, np.stack([x, x + [0, 2, 0], y]), 1.4)
        self.assertAlmostEqual(k[0, 1], np.exp(-0.5 * 4 / 1.4**2))
        self.assertGreater(k[0, 2], k[0, 1])

    def test_sphere_integral_is_monotone_and_finite(self):
        k = sphere(np.array([0.0, 1.0, 4.0, 16.0, 1.0e5]), 1.4)
        self.assertAlmostEqual(k[0], 1.0)
        self.assertTrue(np.all(np.diff(k) < 0))
        self.assertAlmostEqual(k[-1], 0.0)
        with self.assertRaises(ValueError):
            sphere([0, -1], 1.4)

    def test_same_baseline_and_symmetric_source_treatment(self):
        rng = np.random.default_rng(2)
        rule = Rule(fraction=0.85)
        x = rng.normal(size=(18, 6, 3))
        values = rng.normal(size=len(x))
        bank = Basins(x, values, limit=rule.limit)
        d = bank.distance2
        k = np.exp(-0.5 * d / rule.width**2)
        support = values[bank.ids]
        base = consensus(support, d, k, rule)
        orig = bank.free_energy(rule)[bank.ids]
        np.testing.assert_allclose(base - base.min(), orig - orig.min())
        mask = rng.random(len(x)) > 0.6
        first = consensus(support, d, k, rule, mask)
        np.testing.assert_allclose(first, consensus(support, d, k, rule, ~mask))
        np.testing.assert_allclose(base, consensus(support, d, k, rule, mask & ~mask))
        with self.assertRaises(ValueError):
            consensus(support, d, k, rule, mask[:-1])

    def test_proposals_use_the_same_population(self):
        from benchmarks.plumbline.outrigger import METHODS, proposals
        from .spindrift import move

        rng = np.random.default_rng(40)
        g = Chem.MolFromSmiles("COC")
        x = rng.normal(size=(22, 3, 3))
        z = x + 0.02 * rng.normal(size=x.shape)
        s = rng.normal(size=len(x))
        policy = Rule(fraction=0.85)
        bank = Basins(x, s, limit=policy.limit, graph=g)
        ids = bank.ids
        y = proposals(
            g,
            12,
            ids=ids,
            positions=x[ids],
            corrected=z[ids],
            values=s[ids],
            policy=policy,
        )
        self.assertEqual(tuple(y), METHODS)
        first = int(np.argmax(bank.free_energy(policy)[ids]))
        np.testing.assert_allclose(y["mode"][0], move(g, z[ids], s[ids], first))


if __name__ == "__main__":
    unittest.main()
