"""Synthetic checks of the alternate-conformer and tiny comparator studies."""

import unittest
from importlib.util import find_spec
import numpy as np


class Conformers(unittest.TestCase):
    def test_choose_without_modifying_input_or_using_protein(self):
        from test_tributary import sample
        from docking.tributary import chemistry
        from docking.keystone import folio

        system = chemistry.prepare(*sample())
        before = system.ligand.copy()
        a, details = folio.choose(system, count=3)
        np.testing.assert_array_equal(before, system.ligand)
        system.protein[:, :3] += 5
        b, other = folio.choose(system, count=3)
        self.assertEqual(details, other)
        self.assertTrue(details["effective"])
        np.testing.assert_array_equal(a.ligand, b.ligand)
        np.testing.assert_array_equal(a.ligand[:, 3], before[:, 3])
        self.assertLess(abs(a.ligand[:, :3].mean(axis=0)).max(), 1e-9)
        self.assertIs(system.mol, a.mol)
        self.assertEqual(system.hinges, a.hinges)
        with self.assertRaises(ValueError):
            folio.embed(system, 0)

    def test_rigid_fit_forbids_reflection(self):
        from docking.keystone import folio

        points = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]
        )
        perm = [[0, 1, 2, 3]]
        self.assertLess(folio.deviation(points, points[:, [1, 2, 0]] + 5, perm), 1e-10)
        self.assertGreater(folio.deviation(points, points[:, [2, 1, 0]], perm), 0.3)
        self.assertFalse(folio.compatible(((0, 1, 2), ()), ((1, 2, 2), ())))

    def test_fallback_preserves_input(self):
        from unittest.mock import patch
        from test_tributary import sample
        from docking.tributary import chemistry
        from docking.keystone import folio

        system = chemistry.prepare(*sample())
        with patch.object(folio, "embed", return_value=([], "unsupported")):
            new, info = folio.choose(system)
        self.assertIs(new, system)
        self.assertFalse(info["effective"])


@unittest.skipUnless(
    find_spec("scipy") and find_spec("docking.tributary._rill"),
    "Needs training environment",
)
class Trials(unittest.TestCase):
    def test_original_comparison(self):
        from research.keystone import anchor

        xyz = np.array([[1.078089, 2.00234, 0.0]])
        anchor.verify(xyz, xyz + 1e-12)
        with self.assertRaises(ValueError):
            anchor.verify(xyz, xyz + 1e-5)
        with self.assertRaises(ValueError):
            anchor.verify(np.array([0.00005 - 1e-12]), np.array([0.00005 + 1e-12]))

    def test_tree_does_not_read_outcomes(self):
        from research.keystone import wren
        from types import SimpleNamespace

        b = SimpleNamespace(
            size=np.array([3, 1]),
            start=np.array([0, 3]),
            x=np.array([[0], [1], [-1], [5]]),
            columns=lambda v: np.array([0]),
        )
        coef = {"0.term": "clash", "0.cut": 0.0, "0L.leaf": -2, "0R.leaf": 2}
        for form in ("vote", "direct"):
            win = wren.decision(b, np.array([0, 1]), 3, ["clash"], coef, 1, form)
            np.testing.assert_array_equal(win, [1, 0])

    @unittest.skipUnless(find_spec("sklearn"), "Only needed for fitting")
    def test_export(self):
        from sklearn.ensemble import GradientBoostingClassifier
        from research.keystone import wren

        rng = np.random.default_rng(54)
        x = rng.normal(size=(500, 5))
        names = list("abcde")
        model = GradientBoostingClassifier(
            init="zero",
            learning_rate=0.15,
            n_estimators=22,
            max_depth=3,
            min_samples_leaf=10,
            random_state=7,
        ).fit(x, x[:, 0] + x[:, 1] > 0)
        coefs = wren.rules(model, names, 22)
        self.assertLessEqual(len(coefs), 484)
        np.testing.assert_allclose(
            wren.apply(x, names, coefs, 22), model.decision_function(x), atol=1e-9
        )


if __name__ == "__main__":
    unittest.main()
