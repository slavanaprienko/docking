"""Independent search offsets, symmetries and early exit of Archipelago."""

import unittest
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from .archipelago import (
    Island,
    Plan,
    elect,
    seeds,
    stop,
    predict,
    protocol,
    validate_grid,
)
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

    def test_repeated_search_indices_and_coordinates_survive_changes_of_depth(self):
        from types import SimpleNamespace

        case = SimpleNamespace(graph=self.g)
        plan = Plan()
        original = elect(self.g, [self.base])
        first = original.first(self.g)

        def trial(depth, policy):
            with patch(
                "docking.plumbline.archipelago.recover",
                return_value=(self.base, first, self.x),
            ) as run:
                result = predict(case, None, None, seed=11, modes=depth, repeats=policy)
                self.assertEqual(run.call_count, len(result[-1]))
                return result

        a, b = (trial(n, "three") for n in (1, 9))
        self.assertEqual(len(a[-1]), 3)
        self.assertEqual(a[-2], 3 * len(self.x))
        np.testing.assert_allclose(a[0][a[1][0]], b[0][b[1][0]])
        np.testing.assert_allclose(a[0][a[1][0]], first)
        np.testing.assert_array_equal(
            b[3], np.concatenate([self.base.ids + i * len(self.x) for i in range(3)])
        )
        early = trial(1, "adaptive")
        self.assertLessEqual(len(early[-1]), 2)
        self.assertEqual(
            [r["seed"] for r in early[-1]], list(seeds(11, plan))[: len(early[-1])]
        )

    def test_repeated_settings_and_parameter_limit(self):
        from types import SimpleNamespace
        from .rank import parameter_count

        options = dict(
            current="unbiased",
            basin="mode",
            drift=True,
            force=SimpleNamespace(weights=dict.fromkeys(range(68))),
        )
        model = SimpleNamespace(weights=dict.fromkeys([str(i) for i in range(912)]))
        for key in ("three", "adaptive"):
            self.assertEqual(len(protocol(key)), 4)
            self.assertEqual(
                parameter_count(model, **options, repeats=key),
                parameter_count(model, **options) + 4,
            )
            with self.assertRaises(ValueError):
                parameter_count(model, **options, repeats=key, fraction=0.5)
            with self.assertRaises(ValueError):
                validate_grid(key, "full", "mixed", 0.60, True, 2)
            extra = SimpleNamespace(weights=dict.fromkeys(str(i) for i in range(914)))
            with self.assertRaises(ValueError):
                parameter_count(extra, **options, repeats=key)
        with self.assertRaises(ValueError):
            protocol("anything")


if __name__ == "__main__":
    unittest.main()
