"""Independent search offsets, symmetries and early exit of Archipelago."""

import unittest

import numpy as np
from rdkit import Chem

from .archipelago import Island, Plan, elect, seeds, stop
from .basins import Basins
from .rank import rule


def island(g, x, values):
    ids = np.argsort(-values, kind="stable")
    return Island.collect(
        g,
        ids=ids,
        positions=x[ids],
        corrected=x[ids].copy(),
        values=values[ids],
        policy=rule("mode"),
        size=len(ids),
    )


class Archipelago(unittest.TestCase):
    def setUp(self):
        self.g = Chem.MolFromSmiles("CCC")
        rng = np.random.default_rng(17)
        self.x = rng.normal(size=(22, 3, 3))
        self.v = rng.normal(size=22)
        self.base = island(self.g, self.x, self.v)

    def test_first_search_preserves_the_original_vote(self):
        p = rule("mode")
        original = Basins(self.x, self.v, graph=self.g, limit=p.limit)
        scores = original.free_energy(p)[original.ids]
        one = elect(self.g, [self.base])
        np.testing.assert_allclose(one.scores - one.scores.min(), scores - scores.min())
        self.assertAlmostEqual(float(self.base.mass.sum()), 1.0)
        self.assertGreater(one.confidence(), 0)
        self.assertLessEqual(one.confidence(), 1)

    def test_repetition_and_score_origins_do_not_change_a_vote(self):
        shifted = island(self.g, self.x, self.v + 501)
        single = elect(self.g, [self.base])
        for recurrence in (False, True):
            combined = elect(self.g, [self.base, shifted], recurrence=recurrence)
            np.testing.assert_allclose(combined.support, np.tile(single.support, 2))
            np.testing.assert_allclose(combined.scores, np.tile(single.scores, 2))
            np.testing.assert_allclose(combined.first(self.g), single.first(self.g))

    def test_early_exit_respects_symmetry_and_the_receptor_frame(self):
        plan = Plan(support=1.0)
        x = self.x[0]
        one = elect(self.g, [self.base])
        self.assertFalse(stop(self.g, [x], one, plan))
        self.assertTrue(stop(self.g, [x, x[::-1]], one, plan))
        self.assertFalse(stop(self.g, [x, x + 4.0], one, plan))
        self.assertTrue(stop(self.g, [x, x + 4.0, x], one, plan))

    def test_prefix_and_invalid_plans(self):
        self.assertEqual(seeds(2, Plan(1)), (2,))
        chosen = seeds(2, Plan())
        self.assertEqual(chosen[:2], seeds(2, Plan(2)))
        self.assertEqual(len(set(chosen)), 3)
        for kwargs in (dict(rounds=0), dict(support=1.2), dict(agreement=0.0)):
            with self.assertRaises(ValueError):
                Plan(**kwargs)
        with self.assertRaises(ValueError):
            elect(self.g, [])


if __name__ == "__main__":
    unittest.main()
